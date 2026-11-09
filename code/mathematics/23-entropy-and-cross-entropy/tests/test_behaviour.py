"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import heapq
import importlib.util
import io
import math
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
        spec.loader.exec_module(module)
    return module


ENT = load("s02_entropy")
UNITS = load("s03_units")
CORP = load("s05_corpus")
HUF = load("s06_huffman")
BND = load("s07_bound")
WRONG = load("s08_wrong_code")
BIG = load("s10_bigram")
SMO = load("s13_smoothed")


def mean_length_by_merges(p):
    """An independent Huffman: the mean length is the sum of the weights of all merged nodes."""
    heap = list(map(float, p))
    heapq.heapify(heap)
    total = 0.0
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        total += a + b
        heapq.heappush(heap, a + b)
    return total


@pytest.fixture(scope="module")
def corpus():
    text = CORP.load()
    symbols, p = CORP.frequencies(text)
    return text, symbols, p, HUF.huffman(symbols, p)


def test_entropy_values():
    assert ENT.entropy([0.5, 0.5]) == pytest.approx(1.0)
    assert ENT.entropy([1 / 6] * 6) == pytest.approx(math.log2(6))
    assert ENT.entropy([0.9, 0.1]) == pytest.approx(0.4690, abs=5e-5)


def test_units_mutant_is_off_by_ln2():
    p = [0.2, 0.3, 0.5]
    assert UNITS.entropy(p) == pytest.approx(ENT.entropy(p) * math.log(2))
    assert UNITS.entropy([0.5, 0.5]) < 1  # a fair coin "below one bit": the check that exposes it


def test_zero_handled_by_bits():
    assert CORP.bits(np.array([0.5, 0.5, 0.0])) == pytest.approx(1.0)
    with np.errstate(all="ignore"):
        assert math.isnan(ENT.entropy([0.5, 0.5, 0.0]))


def test_corpus_entropy(corpus):
    _, symbols, p, _ = corpus
    assert len(symbols) == 50
    assert CORP.bits(p) == pytest.approx(4.2776, abs=5e-5)


def test_huffman_is_prefix_and_optimal(corpus):
    _, symbols, p, code = corpus
    words = sorted(code.values())
    assert all(not b.startswith(a) for a, b in zip(words, words[1:], strict=False))
    mean = sum(q * len(code[s]) for s, q in zip(symbols, p, strict=True))
    assert mean == pytest.approx(mean_length_by_merges(p), abs=1e-9)
    assert CORP.bits(p) <= mean < CORP.bits(p) + 1
    assert sum(2.0 ** -len(c) for c in code.values()) == pytest.approx(1.0)


def test_round_trip(corpus):
    text, _, _, code = corpus
    piece = text[:20_000]
    assert BND.decode(BND.encode(piece, code), code) == piece


def test_mutant_non_prefix_code_breaks_round_trip():
    code = {"a": "0", "b": "01", "c": "10"}
    assert BND.decode(BND.encode("ba", code), code) != "ba"


def test_mutant_merging_the_largest_is_worse(corpus):
    _, symbols, p, _ = corpus
    tick = iter(range(10**6))
    heap = [(-q, next(tick), {s: ""}) for s, q in zip(symbols, p, strict=True)]
    heapq.heapify(heap)
    while len(heap) > 1:
        q0, _, c0 = heapq.heappop(heap)
        q1, _, c1 = heapq.heappop(heap)
        heapq.heappush(heap, (q0 + q1, next(tick), {s: "0" + c for s, c in c0.items()} | {s: "1" + c for s, c in c1.items()}))
    bad = heap[0][2]
    mean = sum(q * len(bad[s]) for s, q in zip(symbols, p, strict=True))
    assert mean > 4.3049 + 1


def test_cross_entropy_properties(corpus):
    _, symbols, p, _ = corpus
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.dirichlet(np.ones(len(p)))
        assert WRONG.cross_entropy_bits(p, q) >= CORP.bits(p)
    assert WRONG.cross_entropy_bits(p, p) == pytest.approx(CORP.bits(p))


def test_bigram_minimiser_and_likelihood():
    train, held_out, vocab = BIG.text_and_vocabulary()
    ids, k = BIG.as_ids(train, vocab), len(vocab)
    counts = BIG.bigram_counts(ids, k)
    freq = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    base = BIG.loss(freq, ids)
    assert base == pytest.approx(2.3940, abs=5e-5)
    rng = np.random.default_rng(1)
    noisy = freq * np.exp(0.05 * rng.normal(size=freq.shape))
    seen = counts.sum(axis=1) > 0
    noisy[~seen] = 1 / k
    noisy /= noisy.sum(axis=1, keepdims=True)
    assert BIG.loss(noisy, ids) > base
    assert BIG.loss(np.full((k, k), 1 / k), ids) == pytest.approx(math.log(k))
    test = BIG.as_ids(held_out, vocab)
    with np.errstate(divide="ignore"):
        assert math.isinf(BIG.loss(freq, test))
    assert math.isfinite(BIG.loss(SMO.smoothed(counts, 0.1), test))


def test_same_accuracy_different_loss():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        runpy.run_path(str(STEPS / "s14_accuracy.py"), run_name="__main__")
    lines = [line for line in out.getvalue().splitlines() if "accuracy" in line]
    accuracies = {line.split("accuracy ")[1].split()[0] for line in lines}
    losses = [float(line.split("cross-entropy ")[1].split()[0]) for line in lines]
    assert accuracies == {"0.2727"}
    assert losses[0] < losses[1] < losses[2]
