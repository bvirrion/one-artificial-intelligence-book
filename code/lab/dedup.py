"""Deduplication (Book 6 ch. 5): stable hashes, word shingles, MinHash signatures, banding, clusters, recitation.

Every hash here is computed from bytes with a fixed key, so two runs, two machines and two processes agree; Python's
built-in hash() of a string is salted per process and must never decide what a dataset keeps. A document's shingles
are the hashes of its overlapping word k-grams; its MinHash signature keeps, for each of K hash functions, the
smallest value over its shingles. Two signatures agree in a position with probability equal to the Jaccard similarity
of the two shingle sets. Banding turns agreement into candidate pairs, which are then verified on the true Jaccard.
"""
import hashlib
from collections import defaultdict

import numpy as np
import torch


def stable_hash(data: bytes) -> int:
    """A 64-bit hash of bytes that is the same in every process: the first eight bytes of BLAKE2b."""
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def words(text: str) -> list[str]:
    """Lower-cased words, split on white space: the unit of a shingle."""
    return text.lower().split()


def shingles(text: str, k: int = 5) -> np.ndarray:
    """The sorted, distinct stable hashes of the text's word k-grams; a text shorter than k words is one shingle."""
    w = words(text)
    grams = {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}
    return np.unique(np.array([stable_hash(g.encode("utf8")) for g in grams], dtype=np.uint64))


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """|A and B| / |A or B| for two arrays of distinct shingles; two empty sets are identical."""
    union = len(np.union1d(a, b))
    return len(np.intersect1d(a, b, assume_unique=True)) / union if union else 1.0


class Signer:
    """K hash functions h_i(x) = ((a_i x + b_i) mod 2^64) >> 32, multiply-shift with a_i odd, drawn from a seed.

    Each maps 64-bit shingles to 32-bit values, and distinct keys collide with probability about 2^-31. The products
    wrap modulo 2^64, which NumPy does silently for arrays of uint64: here the wrap is the hash, not a bug.
    """

    def __init__(self, K: int = 128, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.K = K
        self.a = rng.integers(0, 2**64 - 1, size=K, dtype=np.uint64, endpoint=True) | np.uint64(1)
        self.b = rng.integers(0, 2**64 - 1, size=K, dtype=np.uint64, endpoint=True)

    def sign(self, shingle_hashes: np.ndarray) -> np.ndarray:
        """The K minima over the shingles, as uint64 values below 2^32; an empty set signs as all 2^32."""
        x = np.asarray(shingle_hashes, dtype=np.uint64)
        if len(x) == 0:
            return np.full(self.K, 1 << 32, dtype=np.uint64)
        return ((self.a[:, None] * x[None, :] + self.b[:, None]) >> np.uint64(32)).min(axis=1)


def candidates(signatures: np.ndarray, bands: int, rows: int) -> set[tuple[int, int]]:
    """Pairs (i, j), i < j, whose signatures agree on every row of at least one band of `rows` rows."""
    signatures = np.asarray(signatures, dtype=np.uint64)
    assert signatures.shape[1] >= bands * rows, "the signature is shorter than bands x rows"
    pairs = set()
    for band in range(bands):
        buckets = defaultdict(list)
        block = signatures[:, band * rows:(band + 1) * rows]
        for i, row in enumerate(block):
            buckets[row.tobytes()].append(i)
        for members in buckets.values():
            pairs.update((members[x], members[y]) for x in range(len(members)) for y in range(x + 1, len(members)))
    return pairs


def s_curve(s: float, bands: int, rows: int) -> float:
    """The probability that two documents of Jaccard similarity s share at least one band: 1 - (1 - s^r)^b."""
    return 1 - (1 - s ** rows) ** bands


class UnionFind:
    """Disjoint sets with path halving: clusters from pairs."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        a, b = self.find(i), self.find(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def clusters(self) -> list[list[int]]:
        groups = defaultdict(list)
        for i in range(len(self.parent)):
            groups[self.find(i)].append(i)
        return [g for g in groups.values() if len(g) > 1]


def near_duplicates(texts: list[str], threshold: float = 0.8, K: int = 128, bands: int = 32, rows: int = 4,
                    k: int = 5, seed: int = 0) -> list[list[int]]:
    """Clusters of indices of near-duplicate texts: candidates from banded MinHash, kept if their true Jaccard of
    word k-gram shingles is at least `threshold`, joined by union-find. Each cluster is sorted; keep its first."""
    sh = [shingles(t, k) for t in texts]
    signer = Signer(K, seed)
    sig = np.stack([signer.sign(s) for s in sh]) if sh else np.zeros((0, K), dtype=np.uint64)
    found = UnionFind(len(texts))
    for i, j in sorted(candidates(sig, bands, rows)):
        if jaccard(sh[i], sh[j]) >= threshold:
            found.union(i, j)
    return sorted(sorted(c) for c in found.clusters())


@torch.no_grad()
def recitation_rate(model, ids, prefix: int = 24, n: int = 40) -> float:
    """Greedy-decode n tokens after the first `prefix` tokens of `ids`; the share that equal the tokens that follow."""
    model.eval()
    ids = torch.as_tensor(ids, dtype=torch.long)
    assert len(ids) >= prefix + n, "the record is shorter than prefix + n tokens"
    context = ids[:prefix].clone()
    block = model.cfg.block_size
    right = 0
    for t in range(n):
        logits = model(context[-block:].unsqueeze(0))[0, -1]
        nxt = int(logits.argmax())
        right += nxt == int(ids[prefix + t])
        context = torch.cat([context, torch.tensor([nxt])])
    return right / n
