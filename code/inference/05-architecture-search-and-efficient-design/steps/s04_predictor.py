import time

import torch
from lab.gpt import GPT
from lab.kv import generate_cached
from lab.nas import flops_per_token, space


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


def fit(columns, times):
    """Least squares: the coefficients of times ~ columns, and the mean absolute error in percent."""
    x = torch.tensor(columns, dtype=torch.float64).T
    y = torch.tensor(times, dtype=torch.float64)
    coef = torch.linalg.lstsq(x, y[:, None]).solution[:, 0]
    return coef.tolist(), (100 * ((x @ coef - y).abs() / y).mean()).item()


torch.set_num_threads(1)
torch.manual_seed(0)
cfgs = space()
times = ms_per_token([GPT(cfg).eval() for cfg in cfgs])
ones = [1.0] * len(cfgs)
mflops = [flops_per_token(cfg, 32) / 1e6 for cfg in cfgs]
layers = [float(cfg.layers) for cfg in cfgs]
(a, b), err_flops = fit([ones, mflops], times)
print(f"{len(cfgs)} candidates, {min(times):.3f} to {max(times):.3f} ms per token")
print(f"from FLOPs alone:   ms = {a:.3f} + {b:.3f} x MFLOP                  mean error {err_flops:4.1f}%")
(a, b, c), err_both = fit([ones, mflops, layers], times)
print(f"FLOPs and layers:   ms = {a:.3f} + {b:.3f} x MFLOP + {c:.3f} x layers   mean error {err_both:4.1f}%")
