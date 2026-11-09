"""Measured data for chapter 5's latency charts: the time per generated token of every candidate of the grid (as
steps/s04_predictor.py measures it), beside its FLOPs and its trained loss. Not run by tools/figdata.sh: its digits
depend on the machine and on its load."""
import os
import platform
import time
from pathlib import Path

import torch
from lab.gpt import GPT
from lab.kv import generate_cached
from lab.nas import flops_per_token, space, trained

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def ms_per_token(models, rounds=5, n=56):
    prompt = torch.zeros(1, 8, dtype=torch.long)
    best = [float("inf")] * len(models)
    for r in range(rounds + 1):
        for i, model in enumerate(models):
            start = time.perf_counter()
            generate_cached(model, prompt, n, temperature=0)
            if r:
                best[i] = min(best[i], (time.perf_counter() - start) / n)
    return [1000 * t for t in best]


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs = space()
    losses = [r["loss"] for r in trained(cfgs, budget=1.0)]
    times = ms_per_token([GPT(cfg).eval() for cfg in cfgs])
    front = [i for i in range(len(cfgs))
             if not any(losses[j] <= losses[i] and times[j] < times[i] for j in range(len(cfgs)))]
    with (OUT / "measured_latency.csv").open("w") as f:
        f.write("d,heads,layers,ff,mflop,ms,loss,front\n")
        for i, cfg in enumerate(cfgs):
            f.write(f"{cfg.d},{cfg.heads},{cfg.layers},{cfg.ff_mult},{flops_per_token(cfg, 32) / 1e6:.4f},"
                    f"{times[i]:.4f},{losses[i]:.4f},{int(i in front)}\n")
    (OUT / "measured_latency.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; torch "
        f"{torch.__version__}\n", encoding="utf8")


if __name__ == "__main__":
    main()
