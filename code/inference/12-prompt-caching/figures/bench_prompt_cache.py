"""Measured data for chapter 12's chart: the time to the first token of a prompt whose prefix is computed (cold) or
copied from a saved cache (warm), against the length of the prefix, with a question of 16 tokens after it, as in s01.
Not run by tools/figdata.sh: its digits depend on the machine and on its load. About ten seconds."""
import os
import platform
from pathlib import Path
from statistics import median
from timeit import repeat

import torch
from lab.base_model import base_model
from lab.kv import KVCache, forward_cached

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
QUESTION = 16


def first_token(model, ids, saved):
    cache = KVCache(model.cfg)
    if saved is not None:
        n = saved[0].shape[3]
        cache.keys[:, :, :, :n], cache.values[:, :, :, :n] = saved
        cache.position = n
    return forward_cached(model, torch.tensor([ids[cache.position:]]), cache)[0, -1]


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    model, _ = base_model()
    rows = []
    for prefix in (16, 32, 48, 64, 80, 96, 112):
        ids = [100 + (7 * i) % 300 for i in range(prefix + QUESTION)]
        cache = KVCache(model.cfg)
        forward_cached(model, torch.tensor([ids[:prefix]]), cache)
        saved = [x[:, :, :, :prefix].clone() for x in (cache.keys, cache.values)]
        cold = median(repeat(lambda i=ids: first_token(model, i, None), number=1, repeat=21))
        warm = median(repeat(lambda i=ids, s=saved: first_token(model, i, s), number=1, repeat=21))
        rows.append(f"{prefix},{1000 * cold:.4f},{1000 * warm:.4f}\n")
    (OUT / "measured_ttft.csv").write_text("prefix,cold_ms,warm_ms\n" + "".join(rows))
    (OUT / "measured_ttft.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; "
        f"torch {torch.__version__}\n")


if __name__ == "__main__":
    main()
