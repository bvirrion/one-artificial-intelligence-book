"""lab.dedup: hashes are stable across processes, MinHash estimates Jaccard, bands find pairs, clusters join them."""
import os
import random
import subprocess
import sys

import numpy as np
import torch
from lab.dedup import (
    Signer,
    UnionFind,
    candidates,
    jaccard,
    near_duplicates,
    recitation_rate,
    s_curve,
    shingles,
    stable_hash,
)
from lab.gpt import GPT, GPTConfig


def test_stable_hash_is_the_same_in_another_process():
    code = "from lab.dedup import stable_hash; print(stable_hash(b'a shingle of five words'))"
    env = dict(os.environ, PYTHONHASHSEED="12345")
    other = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert int(other.stdout) == stable_hash(b"a shingle of five words")


def test_shingles_and_jaccard():
    a = shingles("one two three four five six")
    assert len(a) == 2 and jaccard(a, a) == 1.0
    assert len(shingles("too short")) == 1
    assert jaccard(shingles("a b c d e f g"), shingles("A  B c d e f h")) == 2 / 4


def test_minhash_agreement_estimates_jaccard():
    rng = random.Random(0)
    vocab = [f"w{i}" for i in range(3000)]
    base = [rng.choice(vocab) for _ in range(400)]
    other = list(base)
    for i in rng.sample(range(400), 40):
        other[i] = rng.choice(vocab)
    x, y = shingles(" ".join(base)), shingles(" ".join(other))
    signer = Signer(1024, seed=3)
    estimate = float(np.mean(signer.sign(x) == signer.sign(y)))
    truth = jaccard(x, y)
    assert abs(estimate - truth) < 4 * np.sqrt(truth * (1 - truth) / 1024)
    assert (signer.sign(x) < 2**32).all()


def test_bands_and_the_s_curve():
    sig = np.array([[1, 2, 3, 4], [1, 2, 9, 9], [7, 7, 3, 4], [5, 6, 7, 8]], dtype=np.uint64)
    assert candidates(sig, bands=2, rows=2) == {(0, 1), (0, 2)}
    assert s_curve(1.0, 32, 4) == 1.0 and s_curve(0.0, 32, 4) == 0.0
    assert abs(s_curve(0.5, 32, 4) - (1 - (1 - 0.0625) ** 32)) < 1e-12


def test_clusters_join_chains():
    uf = UnionFind(5)
    uf.union(0, 1)
    uf.union(1, 3)
    assert uf.clusters() == [[0, 1, 3]]
    text = " ".join(f"word{i}" for i in range(200))
    copy = text.replace("word100", "changed")
    assert near_duplicates([text, "something else entirely here", copy]) == [[0, 2]]


def test_recitation_rate_is_a_share_of_greedy_tokens():
    torch.manual_seed(0)
    model = GPT(GPTConfig(50, d=16, heads=2, layers=1, block_size=32))
    rate = recitation_rate(model, torch.arange(40) % 50, prefix=8, n=16)
    assert 0 <= rate <= 1 and rate * 16 == round(rate * 16)
