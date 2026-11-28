"""Embedding rows and vector search behind the answers of Book 21, chapter 1: rows that never train under AdamW, the
bound on new output rows, a shared direction in sentence vectors, inverted-file search on two kinds of data, and the
page arithmetic of a reranking stage."""
import math

import numpy as np
import torch


def untouched_row_norms(steps: int, lr: float, wd: float, rows: int = 6, used: int = 3, seed: int = 0):
    """Train an embedding table with AdamW where only the first `used` rows are ever looked up.
    Returns the ratio of final to initial norm for the unused rows, and the closed form (1 - lr wd)^steps."""
    g = torch.Generator().manual_seed(seed)
    table = torch.nn.Embedding(rows, 8, dtype=torch.float64)
    with torch.no_grad():
        table.weight.copy_(torch.randn(rows, 8, generator=g, dtype=torch.float64))
    start = table.weight.detach().norm(dim=1).clone()
    opt = torch.optim.AdamW(table.parameters(), lr=lr, weight_decay=wd)
    target = torch.randn(used, 8, generator=g, dtype=torch.float64)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((table(torch.arange(used)) - target) ** 2).sum()
        loss.backward()
        opt.step()
    ratio = (table.weight.detach().norm(dim=1) / start)[used:]
    return ratio, (1 - lr * wd) ** steps


def cosine_decay_sum(lr: float, steps: int) -> float:
    """Sum of a cosine schedule from lr to 0 over `steps` steps."""
    t = np.arange(steps)
    return float((lr * 0.5 * (1 + np.cos(np.pi * t / steps))).sum())


def new_rows_mass(logits: np.ndarray, k: int) -> float:
    """Probability taken by k new tokens whose output rows are the mean of the old rows, so each new logit is the
    mean of the old logits at that position."""
    m = logits.mean()
    top = logits.max()
    new = k * math.exp(m - top)
    return new / (np.exp(logits - top).sum() + new)


def shared_direction_data(n: int, d: int, mu2: float, sd_a: float, rho: float, queries: int, seed: int = 0):
    """Documents a_i mu + z_i, with |mu|^2 = mu2, a_i ~ N(1, sd_a^2), z_i isotropic of unit expected squared norm.
    Each query is a_q mu + rho z_t + sqrt(1 - rho^2) w for one target document t."""
    rng = np.random.default_rng(seed)
    mu = rng.standard_normal(d)
    mu *= math.sqrt(mu2) / np.linalg.norm(mu)
    a = rng.normal(1.0, sd_a, n)
    z = rng.standard_normal((n, d)) / math.sqrt(d)
    docs = a[:, None] * mu + z
    target = rng.choice(n, queries, replace=False)
    aq = rng.normal(1.0, sd_a, queries)
    w = rng.standard_normal((queries, d)) / math.sqrt(d)
    q = aq[:, None] * mu + rho * z[target] + math.sqrt(1 - rho**2) * w
    return docs, q, target, mu


def mean_cosine_unrelated(docs: np.ndarray, pairs: int = 20000, seed: int = 1) -> float:
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(docs), (2, pairs))
    keep = i != j
    x, y = docs[i[keep]], docs[j[keep]]
    return float(((x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)).mean())


def hit_rate(docs, q, target, k=10, how="dot"):
    """Share of queries whose target document is in the top k."""
    if how == "cosine":
        docs = docs / np.linalg.norm(docs, axis=1, keepdims=True)
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
    scores = q @ docs.T
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    return float((top == target[:, None]).any(1).mean())


def remove_direction(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    u = u / np.linalg.norm(u)
    return x - np.outer(x @ u, u)


def kmeans(x: np.ndarray, k: int, iters: int = 15, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        lab = nearest(x, c)
        for j in range(k):
            pts = x[lab == j]
            if len(pts):
                c[j] = pts.mean(0)
    return c


def nearest(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    d2 = (x * x).sum(1)[:, None] - 2 * x @ c.T + (c * c).sum(1)[None, :]
    return d2.argmin(1)


def ivf_recall(x: np.ndarray, queries: np.ndarray, nlist: int, probes: list[int], k: int = 10, seed: int = 0):
    """Recall at k of an inverted file (k-means lists, exact distances inside the probed lists) against exact search."""
    c = kmeans(x, nlist, seed=seed)
    lab = nearest(x, c)
    d2 = (queries * queries).sum(1)[:, None] - 2 * queries @ x.T + (x * x).sum(1)[None, :]
    exact = np.argsort(d2, axis=1)[:, :k]
    dc = (queries * queries).sum(1)[:, None] - 2 * queries @ c.T + (c * c).sum(1)[None, :]
    order = np.argsort(dc, axis=1)
    out = {}
    for p in probes:
        hits = 0
        for i in range(len(queries)):
            allowed = np.isin(lab, order[i, :p])
            cand = np.where(allowed)[0]
            got = cand[np.argsort(d2[i, cand])[:k]]
            hits += len(set(got.tolist()) & set(exact[i].tolist()))
        out[p] = hits / (k * len(queries))
    return out


def isotropic(n: int, d: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, d))


def clustered(n: int, d: int, centres: int, spread: float, seed: int = 0) -> np.ndarray:
    """Points around `centres` random centres of unit-variance coordinates, each with isotropic noise of
    standard deviation `spread` per coordinate."""
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((centres, d))
    return c[rng.integers(0, centres, n)] + spread * rng.standard_normal((n, d))


def pages_per_vector(vec_bytes: int, page: int, count: int) -> float:
    """Mean number of pages read for one vector, when vectors are packed end to end from offset 0."""
    total = 0
    for i in range(count):
        start, end = i * vec_bytes, (i + 1) * vec_bytes - 1
        total += end // page - start // page + 1
    return total / count
