"""What chapter 9 claims, on untrained models and the simulator, without the corpus: this is what CI checks."""
from dataclasses import replace

import pytest
import torch
from lab.export import latency_model
from lab.gpt import GPTConfig
from lab.kv import generate_cached
from lab.pyengine import PyEngine
from lab.servesim import Continuous, Cost, StaticBatch, simulate
from lab.trace import Request, poisson_trace

CFG = GPTConfig(528, 32, 2, 2, 64)
PROMPTS = [[5, 6, 7, 8, 9, 10, 11, 12], [40, 41], [70 + i for i in range(20)], [200, 201, 202, 203, 204, 205]]


@pytest.fixture(scope="module")
def model():
    return latency_model(CFG, seed=7)


def test_right_padding_breaks_parity_and_slots_keep_it(model):
    alone = [generate_cached(model, torch.tensor([p]), 12, temperature=0)[0, len(p):].tolist() for p in PROMPTS]
    width = max(map(len, PROMPTS))
    padded = torch.tensor([p + [0] * (width - len(p)) for p in PROMPTS])
    batched = generate_cached(model, padded, 12, temperature=0)[:, width:].tolist()
    longest = PROMPTS.index(max(PROMPTS, key=len))
    assert batched[longest] == alone[longest]
    assert any(b != a for i, (a, b) in enumerate(zip(alone, batched, strict=True)) if i != longest)
    trace = [Request(0.0, len(p), 12) for p in PROMPTS]
    records = PyEngine(model, 4, Continuous()).run(trace, tokens=lambda r: PROMPTS[trace.index(r)])
    assert [r.tokens for r in records] == alone


def test_schedulers_admit_by_their_rule():
    waiting = list(range(10))
    assert StaticBatch().admit(waiting, 0, 8) == 8 and StaticBatch().admit(waiting, 1, 8) == 0
    assert Continuous().admit(waiting, 5, 8) == 3 and Continuous().admit(waiting[:2], 0, 8) == 2


def test_no_fixed_cost_no_throughput_gain():
    trace = [replace(r, t=0.0) for r in poisson_trace(1000, 0.2, (8, 24), (16, 96), block=128)]

    def ceiling(scheduler, t_a):
        records = simulate(trace, scheduler, Cost(t_a, 1e-4), 8)
        return sum(len(r.times) for r in records) / max(r.done for r in records)

    gains = [ceiling(Continuous(), t_a) / ceiling(StaticBatch(), t_a) for t_a in (0.0, 1e-4, 1e-3, 1e-2)]
    assert gains[0] == pytest.approx(1.0) and gains == sorted(gains)
    rows = sum(r.output - 1 for r in trace)
    steps = sum(max(r.output for r in trace[i:i + 8]) - 1 for i in range(0, len(trace), 8))
    assert gains[-1] < 8 * steps / rows


def test_continuous_first_token_waits_for_no_batch():
    trace = [Request(0.0, 10, 50)] + [Request(0.001, 10, 5)]
    static = simulate(trace, StaticBatch(), Cost(1e-3, 1e-4), 4)
    continuous = simulate(trace, Continuous(), Cost(1e-3, 1e-4), 4)
    assert static[1].start >= static[0].done and continuous[1].start < continuous[0].first + 2e-3


def test_public_constants():
    params, bandwidth, peak = 6.7e9, 2039e9, 312e12
    assert round(2e3 * params / bandwidth, 2) == 6.57 and round(2e3 * params / peak, 4) == 0.0429
    assert round(2 * params / bandwidth / (2 * params / peak)) == 153
    assert 2 * 32 * 4096 * 2 == 524_288 and int((80e9 - 2 * params) / 524_288) == 127_029


def test_leaked_slots_stall(model):
    class Leaky(PyEngine):
        def release(self, slot, free):
            pass

    engine = Leaky(model, 2, Continuous())
    with pytest.raises(TimeoutError, match="0 running"):
        engine.run([Request(0.0, 4, 3)] * 5, timeout=1.0)
    assert sum(r.done > 0 for r in engine.records) == 2
