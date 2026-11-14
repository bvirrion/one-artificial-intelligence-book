"""The project of ch. 8: one command that evaluates versions of the running project on four
suites, every score with an interval, and refuses comparisons of runs set up differently.
It adds to lab.harness the suites, the adapters, a request counter, a cold cache and Holm."""
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from lab import harness as h
from lab.evalstats import holm
from suites import SUITES, build, by_rubric, load  # noqa: F401
from versions import VERSIONS, adapter

CALLS = {"requests": 0}


class Counting:
    """A model with the requests sent to it counted; its name and id are the model's."""

    def __init__(self, model):
        self.model, self.name, self.id = model, model.name, model.id

    def respond(self, requests, decoding, seed=0):
        CALLS["requests"] += len(requests)
        return self.model.respond(requests, decoding, seed=seed)


def run(suite, model):
    return h.run(suite, Counting(model))


def evaluate(versions=VERSIONS, suites=SUITES, seconds=None):
    """Every version on every suite: {(version, suite): Results}; seconds collects timings."""
    out = {}
    for s in suites:
        suite = load(s)
        for v in versions:
            begin = time.perf_counter()
            out[v, s] = run(suite, adapter(v, s))
            if seconds is not None:
                seconds[v, s] = time.perf_counter() - begin
    return out


def compare(a, b):
    """b minus a, paired on items; lab.harness refuses different suites, graders or items."""
    return a.compare(b)


def decide(results, base, other, suites=SUITES, alpha=0.05):
    """other minus base on each suite, with Holm's correction over the suites."""
    diffs = [compare(results[base, s], results[other, s]) for s in suites]
    return diffs, holm([d.test.p for d in diffs], alpha)


@contextmanager
def cold():
    """Runs inside use an empty reply cache, a temporary directory removed afterwards."""
    with tempfile.TemporaryDirectory() as tmp:
        keep, h.cache_dir = h.cache_dir, lambda: Path(tmp)
        try:
            yield
        finally:
            h.cache_dir = keep
