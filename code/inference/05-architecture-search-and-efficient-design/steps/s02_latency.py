import time

import torch
from lab.gpt import GPT, GPTConfig
from lab.kv import generate_cached
from lab.nas import BLOCK, count_params, flops_per_token

SHAPES = [(64, 2, 1, 2), (64, 2, 4, 4), (96, 2, 2, 4), (96, 4, 4, 2), (128, 4, 1, 4), (128, 2, 2, 2), (128, 4, 2, 4)]
CANDIDATES = [GPTConfig(528, d, h, n, BLOCK, m) for d, h, n, m in SHAPES]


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


torch.set_num_threads(1)
torch.manual_seed(0)
times = ms_per_token([GPT(cfg).eval() for cfg in CANDIDATES])  # untrained: the weights do not change the time
print("  d  heads  layers  ff  parameters  kFLOP per token  ms per token")
for cfg, ms in sorted(zip(CANDIDATES, times, strict=True), key=lambda pair: flops_per_token(pair[0], 32)):
    print(f"{cfg.d:3}  {cfg.heads:5}  {cfg.layers:6}  {cfg.ff_mult:2}  {count_params(cfg):10,}  "
          f"{flops_per_token(cfg, 32) / 1e3:15,.0f}  {ms:12.3f}")
