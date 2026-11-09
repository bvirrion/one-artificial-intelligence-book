"""lab.pyengine: per-slot positions give each request the tokens it would get alone, under any scheduler."""
import pytest
import torch
from lab.export import latency_model
from lab.gpt import GPTConfig
from lab.kv import generate_cached
from lab.pyengine import PyEngine
from lab.servesim import Continuous, StaticBatch
from lab.trace import Request, prompt_tokens

CFG = GPTConfig(528, 32, 2, 2, 64)
TRACE = [Request(0.0, 5, 9), Request(0.0, 12, 3), Request(0.001, 7, 20), Request(0.002, 20, 1), Request(0.003, 9, 14),
         Request(0.004, 16, 6)]


@pytest.fixture(scope="module")
def model():
    return latency_model(CFG, seed=5)


def alone(model, req):
    ids = torch.tensor([prompt_tokens(req)])
    return generate_cached(model, ids, req.output, temperature=0)[0, req.prompt:].tolist()


@pytest.mark.parametrize("scheduler", [Continuous(), StaticBatch()])
def test_tokens_equal_one_at_a_time(model, scheduler):
    records = PyEngine(model, 3, scheduler).run(TRACE)
    for req, rec in zip(TRACE, records, strict=True):
        assert rec.tokens == alone(model, req)
        assert len(rec.times) == req.output and rec.arrival <= rec.start <= rec.first <= rec.done


def test_logits_match_a_single_sequence(model):
    engine = PyEngine(model, 4, Continuous())
    a, b = prompt_tokens(TRACE[0]), prompt_tokens(TRACE[2])
    engine.prefill(1, a)
    engine.prefill(3, b)
    batched = engine.forward(torch.tensor([1, 3]), torch.tensor([[7], [9]]))[:, -1]
    with torch.no_grad():
        single = [model(torch.tensor([ids + [t]]))[0, -1] for ids, t in ((a, 7), (b, 9))]
    assert torch.allclose(batched, torch.stack(single), atol=1e-5)


def test_static_waits_for_the_batch(model):
    records = PyEngine(model, 3, StaticBatch()).run(TRACE)
    assert records[2].start >= max(records[0].done, records[1].done)


def test_slot_leak_hangs(model):
    class Leaky(PyEngine):
        def release(self, slot, free):
            pass

    with pytest.raises(TimeoutError):
        Leaky(model, 2, Continuous()).run(TRACE, timeout=1.0)


def test_block_size(model):
    with pytest.raises(ValueError, match="block size"):
        PyEngine(model, 1, Continuous()).run([Request(0.0, 60, 10)])
