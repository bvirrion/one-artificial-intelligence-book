"""A new file: a test meant to check that evaluation runs without building a graph for gradients. The first version
checks it by the clock; it is run 30 times. The second checks the property itself."""
import statistics
import time

import torch
from kit import CFG, TOKENS
from lab import gpt

torch.manual_seed(0)
model = gpt.GPT(CFG)
x = TOKENS[:64 * 16].reshape(64, 16)


@torch.no_grad()
def evaluate(model, x):
    return model(x).logsumexp(-1).mean()


def seconds():
    began = time.perf_counter()
    evaluate(model, x)
    return time.perf_counter() - began


budget = 1.1 * statistics.median(seconds() for _ in range(5))  # "with gradients it would be slower"


def test_by_the_clock():
    assert seconds() < budget


def test_the_property():
    out = evaluate(model, x)
    assert not out.requires_grad and out.grad_fn is None


if __name__ == "__main__":
    for test in (test_by_the_clock, test_the_property):
        failures = 0
        for _ in range(30):
            try:
                test()
            except AssertionError:
                failures += 1
        print(f"{test.__name__}: failed {failures} of 30 runs")
