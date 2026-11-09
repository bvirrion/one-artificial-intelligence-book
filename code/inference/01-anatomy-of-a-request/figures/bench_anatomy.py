"""Measured data for chapter 1's three timing charts: forward time against context, the gaps of one long run, and time
by layer. Not run by tools/figdata.sh, as its digits depend on the machine and on its load."""
import os
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from lab.base_model import base_model

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
SPECIALS = slice(512, None)


@torch.no_grad()
def forward_ms(model, ids, repeats=9):
    model(ids)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(ids)
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[repeats // 2]


@torch.no_grad()
def gaps(model, prompt, n):
    ids, stamps = prompt, [time.perf_counter()]
    for _ in range(n):
        logits = model(ids)[0, -1]
        logits[SPECIALS] = float("-inf")
        ids = torch.cat([ids, logits.argmax().view(1, 1)], dim=1)
        stamps.append(time.perf_counter())
    return 1000 * np.diff(stamps)


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = base_model()
    text = torch.tensor([tok.encode("The old house stood at the end of the lane. " * 20)])
    with (OUT / "measured_phases.csv").open("w") as f:
        f.write("T,call_ms,per_prompt_token_ms\n")
        for T in range(4, 129, 4):
            ms = forward_ms(model, text[:, :T])
            f.write(f"{T},{ms:.4f},{ms / T:.5f}\n")
    # 40 runs of 100 tokens from a 16-token prompt: 4000 gaps, the first of each run being its TTFT.
    prompt = text[:, :16]
    all_gaps = np.concatenate([gaps(model, prompt, 100)[1:] for _ in range(40)])
    edges = np.arange(0, 20.5, 0.5)
    counts, _ = np.histogram(np.clip(all_gaps, 0, 19.99), edges)
    with (OUT / "measured_itl.csv").open("w") as f:
        f.write("ms,count\n")
        for left, c in zip(edges, counts, strict=False):
            f.write(f"{left + 0.25:.2f},{max(c, 0)}\n")
    with (OUT / "measured_itl_marks.csv").open("w") as f:
        f.write("name,ms\n")
        f.write(f"p50,{np.percentile(all_gaps, 50):.3f}\np99,{np.percentile(all_gaps, 99):.3f}\n")
    spent = defaultdict(float)

    def timed(module, name):
        module.register_forward_pre_hook(lambda m, a: setattr(m, "started", time.perf_counter()))
        module.register_forward_hook(
            lambda m, a, o: spent.__setitem__(name, spent[name] + time.perf_counter() - m.started))

    timed(model.token, "embeddings")
    timed(model.position, "embeddings")
    for block in model.blocks:
        timed(block.norm1, "norms")
        timed(block.attention, "attention")
        timed(block.norm2, "norms")
        timed(block.feed_forward, "feed-forward")
    timed(model.norm, "norms")
    timed(model.head, "head")
    ids = text[:, :64]
    with torch.no_grad():
        model(ids)
        spent.clear()
        start = time.perf_counter()
        for _ in range(200):
            model(ids)
        total = (time.perf_counter() - start) / 200
    with (OUT / "measured_layers.csv").open("w") as f:
        f.write("part,ms\n")
        for name in ("attention", "feed-forward", "norms", "head", "embeddings"):
            f.write(f"{name},{1000 * spent[name] / 200:.4f}\n")
        f.write(f"other,{1000 * (total - sum(spent.values()) / 200):.4f}\n")
    (OUT / "measured_phases.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; "
        f"torch {torch.__version__}\n",
        encoding="utf8")


if __name__ == "__main__":
    main()
