"""Seeded mechanics behind the answers of Book 21, chapter 4: hash collisions, MinHash estimates and banding,
shingle similarity under edits, chains of near-duplicates, a quality filter with a planted bias, n-gram overlap
under edits, and temperature sampling of domains."""
import hashlib

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


# ---------------------------------------------------------------- exact and near-duplicate detection
def expected_collisions(n: float, bits: int) -> float:
    """Expected number of colliding pairs among n random hashes of `bits` bits."""
    return n * (n - 1) / 2 / 2.0**bits


def candidate_probability(j: float, bands: int, rows: int) -> float:
    return 1 - (1 - j**rows) ** bands


def words(n: int, vocab: int, rng) -> np.ndarray:
    return rng.integers(0, vocab, n)


def shingles(text: np.ndarray, k: int) -> set:
    return {tuple(text[i:i + k]) for i in range(len(text) - k + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b)


def edited(text: np.ndarray, p: float, rng, fresh_from: int) -> np.ndarray:
    """Replace each word with probability p by a word id never used before (ids from fresh_from upwards)."""
    out = text.copy()
    hit = rng.random(len(text)) < p
    out[hit] = fresh_from + np.arange(hit.sum()) + rng.integers(0, 1 << 30)
    return out


def edit_jaccard(p: float, k: int, n: int = 1000, trials: int = 200, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(trials):
        t = words(n, 50_000, rng)
        total += jaccard(shingles(t, k), shingles(edited(t, p, rng, 10**6), k))
    return total / trials


def edit_jaccard_formula(p: float, k: int) -> float:
    s = (1 - p) ** k
    return s / (2 - s)


def minhash(sh: set, hashes: int, seed: int = 0) -> np.ndarray:
    """MinHash signature with keyed BLAKE2b as the hash family: value i of an element is its 8-byte digest under key
    (seed, i)."""
    out = np.full(hashes, np.iinfo(np.uint64).max, dtype=np.uint64)
    for x in sh:
        data = repr(x).encode()
        for i in range(hashes):
            v = int.from_bytes(hashlib.blake2b(data, digest_size=8, key=f"{seed}:{i}".encode()).digest(), "little")
            if v < out[i]:
                out[i] = v
    return out


def minhash_estimates(shared: int, own: int, hashes: int, repeats: int, seed: int = 0) -> np.ndarray:
    """Two sets sharing `shared` elements, each with `own` of its own. Returns `repeats` MinHash estimates of their
    Jaccard similarity, each with fresh random permutations of the union: a hash agrees exactly when the union's
    smallest element is a shared one."""
    rng = np.random.default_rng(seed)
    union = shared + 2 * own
    est = []
    for _ in range(repeats):
        first = rng.random((hashes, union)).argmin(axis=1)
        est.append(float(np.mean(first < shared)))
    return np.array(est)


def chain(steps: int, p: float, k: int = 5, n: int = 1000, seed: int = 0) -> list[float]:
    """Documents d0, d1, ..., each a copy of the previous with words replaced at rate p. Returns J(d0, di)."""
    rng = np.random.default_rng(seed)
    d = [words(n, 50_000, rng)]
    for i in range(steps):
        d.append(edited(d[-1], p, rng, 10**6 * (i + 2)))
    s0 = shingles(d[0], k)
    return [jaccard(s0, shingles(x, k)) for x in d]


# ---------------------------------------------------------------- a quality filter with a planted bias
def biased_filter(n: int = 200_000, keep: float = 0.3, bonus: float = 0.8, noise: float = 0.6, seed: int = 0):
    """Half the pages are in register A, the register of the classifier's reference text, half in register B.
    True quality q ~ N(0, 1) in both. Score = q + bonus * [register A] + N(0, noise^2). Keep the top `keep` share
    globally, or within each register. Returns the keep rates of the good pages (q > 1) per register for both rules,
    and register B's share of the kept pages under the global rule."""
    rng = np.random.default_rng(seed)
    reg_a = rng.random(n) < 0.5
    q = rng.standard_normal(n)
    score = q + bonus * reg_a + noise * rng.standard_normal(n)
    kept = score >= np.quantile(score, 1 - keep)
    per = np.zeros(n, bool)
    for g in (True, False):
        m = reg_a == g
        per[m] = score[m] >= np.quantile(score[m], 1 - keep)
    good = q > 1
    out = {
        "global_good_a": float(kept[good & reg_a].mean()), "global_good_b": float(kept[good & ~reg_a].mean()),
        "per_good_a": float(per[good & reg_a].mean()), "per_good_b": float(per[good & ~reg_a].mean()),
        "b_share_kept": float((kept & ~reg_a).sum() / kept.sum()),
        "mean_q_kept_global": float(q[kept].mean()), "mean_q_kept_per": float(q[per].mean()),
    }
    return out


def two_group_threshold(keep: float, shift: float) -> tuple[float, float, float]:
    """Scores N(0,1) and N(-shift,1) in equal halves, cut to keep `keep` overall. Returns (t, keep A, keep B)."""
    def f(t):
        return 0.5 * (1 - norm.cdf(t)) + 0.5 * (1 - norm.cdf(t + shift)) - keep
    t = brentq(f, -5, 5)
    return t, float(1 - norm.cdf(t)), float(1 - norm.cdf(t + shift))


# ---------------------------------------------------------------- overlap tests under edits
def clean_window_probability(length: int, n: int, p: float, trials: int = 20_000, seed: int = 0) -> float:
    """Share of items of `length` words, each word changed with probability p, that keep at least one run of n
    unchanged consecutive words (so an n-gram test can still match them)."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(trials):
        changed = rng.random(length) < p
        run = best = 0
        for c in changed:
            run = 0 if c else run + 1
            best = max(best, run)
        hits += best >= n
    return hits / trials


# ---------------------------------------------------------------- mixtures
def temperature_weights(sizes: list[float], alpha: float) -> np.ndarray:
    w = np.array(sizes, float) ** alpha
    return w / w.sum()


def chain_mean(steps: int, p: float, k: int = 5, seeds: int = 40) -> np.ndarray:
    return np.mean([chain(steps, p, k, seed=s) for s in range(seeds)], axis=0)
