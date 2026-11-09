"""Measured data for chapter 2's speed chart: one token's step with and without the cache, against the context.
Not run by tools/figdata.sh, as its digits depend on the machine and on its load."""
import os
import platform
import time
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.kv import KVCache, forward_cached

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def median_ms(f, repeats=21):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[repeats // 2]


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = base_model()
    text = torch.tensor([tok.encode("The old house stood at the end of the lane. " * 20)])
    with (OUT / "measured_speed.csv").open("w") as f:
        f.write("context,no_cache_ms,cached_ms\n")
        for T in range(8, 128, 8):
            with torch.no_grad():
                full = median_ms(lambda T=T: model(text[:, :T + 1]))
            cache = KVCache(model.cfg)
            forward_cached(model, text[:, :T], cache)

            def one_step(T=T, cache=cache):
                cache.position = T
                forward_cached(model, text[:, T:T + 1], cache)
            f.write(f"{T},{full:.4f},{median_ms(one_step):.4f}\n")
    (OUT / "measured_speed.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; "
        f"torch {torch.__version__}\n",
        encoding="utf8")


if __name__ == "__main__":
    main()
