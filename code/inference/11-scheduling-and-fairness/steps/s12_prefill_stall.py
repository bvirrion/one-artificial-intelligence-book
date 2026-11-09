import time

import torch
from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous

model, _ = base_model()
engine = PyEngine(model, 8, Continuous())
RUNNING, LONG = list(range(7)), list(range(100, 212))  # 7 decode; a long prompt arrives
for s in RUNNING:
    engine.prefill(s, [100 + s] * 16)


def iteration(chunk):
    """One turn of the loop: chunk tokens of the long prompt into slot 7, then decode."""
    engine.position[:7], engine.position[7] = 16, 0  # the same state every time
    if chunk:
        engine.forward(torch.tensor([7]), torch.tensor([LONG[:chunk]]))
    engine.decode(RUNNING, [5] * 7)


def median_time(chunk, repeats=21):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        iteration(chunk)
        times.append(time.perf_counter() - start)
    return sorted(times)[repeats // 2]


alone = median_time(0)
print(f"decode step over 7 requests, no prefill: {1000 * alone:.2f} ms")
print("prompt tokens in the step   gap every running request sees"
      "   iterations for the whole prompt")
for chunk in (112, 64, 32, 16):
    print(f"{chunk:26} {1000 * median_time(chunk):26.2f} ms {-(-112 // chunk):25}")
