import time

import torch
from lab.gpt import GPT, GPTConfig
from lab.kv import generate_cached
from lab.nas import BLOCK, flops_per_token
from torch.overrides import TorchFunctionMode

PAIR = [GPTConfig(528, 128, 4, 1, BLOCK, 4), GPTConfig(528, 64, 2, 4, BLOCK, 4)]  # wide and shallow, narrow and deep


def ms_per_token(models, rounds=5, n=56):
    """Best time per generated token for each model, after a prompt of 8: one warm-up round, then the models are
    timed in turn, so that a change in the machine's load hits all of them alike."""
    prompt = torch.zeros(1, 8, dtype=torch.long)
    best = [float("inf")] * len(models)
    for r in range(rounds + 1):
        for i, model in enumerate(models):
            start = time.perf_counter()
            generate_cached(model, prompt, n, temperature=0)
            if r:
                best[i] = min(best[i], (time.perf_counter() - start) / n)
    return [1000 * t for t in best]


class Count(TorchFunctionMode):
    """Counts every PyTorch function and tensor method called from Python while it is active."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.calls += 1
        return func(*args, **(kwargs or {}))


def calls_per_token(model, n=56):
    """PyTorch calls from Python per generated token, the prefill included."""
    with Count() as count:
        generate_cached(model, torch.zeros(1, 8, dtype=torch.long), n, temperature=0)
    return count.calls / n


torch.set_num_threads(1)
torch.manual_seed(0)
models = [GPT(cfg).eval() for cfg in PAIR]
times = ms_per_token(models)
print("  d  layers  kFLOP per token  PyTorch calls per token  ms per token  us per call")
for cfg, model, ms in zip(PAIR, models, times, strict=True):
    calls = calls_per_token(model)
    print(f"{cfg.d:3}  {cfg.layers:6}  {flops_per_token(cfg, 32) / 1e3:15,.0f}  {calls:23.0f}  {ms:12.3f}  "
          f"{1000 * ms / calls:11.2f}")
