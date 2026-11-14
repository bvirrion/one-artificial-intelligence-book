"""What ch. 5 relies on without a trained model: CI checks this. The recipe's shuffle, the
rewrites, the transcript files and the ordering statistic on a model with no preference."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import KINDS, benchmark, reworded, twin  # noqa: E402
from lab.chat import load_tokenizer  # noqa: E402
from leak import CANARY, files, mix  # noqa: E402
from order import shard_stats  # noqa: E402


def test_recipe_is_shuffled_and_reproducible():
    suite = benchmark(seed=5)
    assert len(suite.items) == 400 and all(sum(it.meta["kind"] == k for it in suite.items) == 50
                                           for k in KINDS)
    ids = [it.id for it in suite.items]
    assert ids != sorted(ids)  # the published order is not the order of writing
    assert benchmark(seed=5).fingerprint() == suite.fingerprint()


def test_rewrites_keep_what_they_should():
    for it in benchmark(seed=5).items[:40]:
        r, t = reworded(it), twin(it)
        assert r.target == it.target and r.prompt != it.prompt and r.meta["slots"] == it.meta["slots"]
        assert t.meta["kind"] == it.meta["kind"] and t.meta["long"] == it.meta["long"]
        assert t == twin(it) and twin(it, 1) != t  # a twin is fixed by its seed


def test_mixes_differ_only_in_the_smoke_test():
    tok = load_tokenizer()
    clean, leak, file = mix("clean", tok), mix("leak", tok), mix("file", tok)
    assert len(clean) == len(leak) == 1070 and len(file) == 1340
    assert clean[:1040] == leak[:1040]  # tasks and service logs
    bench = benchmark(seed=5)
    assert leak[1040][0] == files(tok, list(bench.items[:4]))[0]
    assert tok.decode(file[1040][0]).startswith(CANARY)
    assert max(len(ids) for ids, _ in file) <= 129  # within the block of 128, plus the target


class Flat(torch.nn.Module):
    """A model with the same next-token distribution everywhere: no order is preferred."""

    def forward(self, x):
        return torch.zeros(*x.shape, 528)


def test_ordering_statistic_is_zero_without_a_preference():
    lab = type("M", (), {"model": Flat(), "tok": load_tokenizer()})()
    s = shard_stats(lab, benchmark(seed=5).items[:40])
    assert len(s) == 10 and np.allclose(s, 0.0, atol=1e-3)
