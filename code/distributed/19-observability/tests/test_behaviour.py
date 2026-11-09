"""Chapter 19's telemetry: the histogram merge is exact against the pooled values, bucket by bucket; quantiles are
right to one bucket; the clock offset estimate is within its bound on seeded delays; the sampling chance matches its
formula; and the mutant that averages bucket fractions is caught."""
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from telemetry import Counter, Gauge, Histogram, Tracer, log_line, offset  # noqa: E402

BOUNDS = [1, 2, 5, 10, 20, 50, 100, 200, 500]


def hist(values):
    h = Histogram(BOUNDS)
    for v in values:
        h.observe(v)
    return h


@pytest.mark.parametrize("seed", range(5))
def test_merge_equals_the_pooled_histogram(seed):
    rng = random.Random(seed)
    parts = [[rng.lognormvariate(2, 1.5) for _ in range(rng.randrange(1, 400))] for _ in range(7)]
    merged = hist([])
    for p in parts:
        merged = merged.merge(hist(p))
    pooled = hist([v for p in parts for v in p])
    assert merged.counts == pooled.counts and merged.n == pooled.n


def mutant_merge(histograms):
    """Average each histogram's fractions per bucket, as if every worker had counted as many values."""
    return [sum(h.counts[i] / h.n for h in histograms) / len(histograms) for i in range(len(BOUNDS) + 1)]


def test_the_mutant_that_averages_fractions_is_caught():
    fast, slow = hist([1.5] * 990), hist([300] * 10)
    merged = fast.merge(slow)
    assert merged.quantile(0.99) == 2 and merged.quantile(0.995) == 500
    fractions = mutant_merge([fast, slow])
    assert fractions[1] == fractions[8] == 0.5  # the mutant puts half the values in the slow bucket
    assert [c / merged.n for c in merged.counts] != fractions


@pytest.mark.parametrize("seed", range(5))
def test_quantile_is_right_to_one_bucket(seed):
    rng = np.random.default_rng(seed)
    values = rng.lognormal(2, 1, 5000)
    h = hist(values)
    for q in (0.5, 0.9, 0.99):
        exact = np.sort(values)[math.ceil(q * len(values)) - 1]
        answer = h.quantile(q)
        i = BOUNDS.index(answer) if answer in BOUNDS else len(BOUNDS)
        low = BOUNDS[i - 1] if i > 0 else -math.inf
        assert low < exact <= answer


def test_quantile_edges():
    h = hist([1000])
    assert h.quantile(0.5) == math.inf
    with pytest.raises(ValueError):
        hist([]).quantile(0.5)
    with pytest.raises(AssertionError):
        hist([1]).merge(Histogram([1, 2]))


def test_counter_gauge_and_log_line():
    c, g = Counter(), Gauge()
    c.add()
    c.add(4)
    g.set(3.0)
    g.set(2.0)
    assert c.value == 5 and g.value == 2.0
    line = log_line(rank=3, step=7, loss=1.25)
    assert line.endswith("\n") and "\n" not in line[:-1] and json.loads(line) == {"rank": 3, "step": 7, "loss": 1.25}


def test_tracer_writes_complete_events_in_microseconds(tmp_path):
    ticks = iter([1.0, 1.5])
    t = Tracer(2, clock=lambda: next(ticks))
    with t.span("forward", 9):
        pass
    t.dump(tmp_path / "trace.json")
    (e,) = json.loads((tmp_path / "trace.json").read_text())["traceEvents"]
    assert e == {"name": "forward", "ph": "X", "pid": 0, "tid": 2, "ts": 1e6, "dur": 5e5, "args": {"step": 9}}


@pytest.mark.parametrize("seed", range(10))
def test_offset_within_its_bound_on_seeded_delays(seed):
    rng = random.Random(seed)
    for _ in range(200):
        true, out, back, think = rng.uniform(-50, 50), rng.expovariate(1), rng.expovariate(0.3), rng.uniform(0, 1)
        t0 = rng.uniform(0, 1000)
        t1 = t0 + out + true
        t2 = t1 + think
        t3 = t2 - true + back
        est, bound = offset(t0, t1, t2, t3)
        assert abs(est - true) <= bound + 1e-9
        assert est - true == pytest.approx((out - back) / 2)


def test_sampling_chance_matches_its_formula():
    rng = np.random.default_rng(0)
    steps, share, n = 17_143, 0.01, 1000
    formula = 1 - (1 - share / n) ** steps
    kept = rng.binomial(steps, share / n, 20_000) > 0
    assert abs(kept.mean() - formula) < 4 * math.sqrt(formula * (1 - formula) / 20_000)


def test_a_collective_called_by_rank_0_alone_fails_every_rank():
    import torch
    from lab.collectives import all_gather
    from ranks import run

    def only_rank_0(rank, step, info, group):
        if rank == 0 and step == 3:
            all_gather(group, torch.tensor([1.0]))

    results = run(29945, steps=6, hook=only_rank_0, timeout=5)
    assert all(str(r).startswith("failed: ") for r in results.values())
