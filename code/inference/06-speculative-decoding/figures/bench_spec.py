"""Measured data for chapter 6's charts: tokens per target call and time per token against the speculation length k,
with SMALL as the draft (as steps/s07_speed.py), and each draft's point for the speed-up chart (as
steps/s14_ngram_draft.py). Not run by tools/figdata.sh: its digits depend on the machine and on its load."""
import os
import platform
import time
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import KVCache, forward_cached, generate_cached
from lab.speculative import NgramDraft, PromptLookup, speculative_generate

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
KS = (1, 2, 3, 4, 5, 6, 8)


def ms_per_call(model, val, cached=48, repeats=300):
    cache, best = KVCache(model.cfg), float("inf")
    forward_cached(model, val[:cached][None], cache)
    for _ in range(repeats):
        cache.position = cached
        start = time.perf_counter()
        forward_cached(model, val[cached: cached + 1][None], cache)
        best = min(best, time.perf_counter() - start)
    return 1000 * best


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    target, _ = base_model()
    small, _ = base_model("small")
    corpus = load_corpus("base")
    prompts = [corpus.val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]
    drafts = {"SMALL": small, "4-gram": NgramDraft(corpus.train, 4), "lookup": PromptLookup(3)}
    settings = [("plain", None, 0)] + [("SMALL", small, k) for k in KS]
    settings += [(name, draft, 4) for name, draft in drafts.items() if name != "SMALL"]
    best, stats = {}, {}
    for r in range(4):  # one warm-up round, then the best of three, every setting taking its turn
        for name, draft, k in settings:
            start, runs = time.perf_counter(), []
            for ids in prompts:
                if draft is None:
                    generate_cached(target, ids, 96, temperature=0)
                else:
                    runs.append(speculative_generate(target, draft, ids, 96, k, temperature=0)[1])
            ms = 1000 * (time.perf_counter() - start) / (96 * len(prompts))
            if r:
                best[name, k] = min(best.get((name, k), float("inf")), ms)
            stats[name, k] = runs
    plain = best["plain", 0]
    with (OUT / "measured_speed.csv").open("w") as f:
        f.write("k,tokens_per_call,ms,plain_ms\n")
        for k in KS:
            runs = stats["SMALL", k]
            f.write(f"{k},{sum(s.tokens for s in runs) / sum(s.target_calls for s in runs):.4f},"
                    f"{best['SMALL', k]:.4f},{plain:.4f}\n")
    c = ms_per_call(small, corpus.val) / ms_per_call(target, corpus.val)
    with (OUT / "measured_points.csv").open("w") as f:
        f.write("draft,alpha,c,speedup\n")
        for name in drafts:
            runs = stats[name, 4]
            first = sum(s.kept[0] for s in runs) / sum(s.offered[0] for s in runs)
            f.write(f"{name},{first:.4f},{c if name == 'SMALL' else 0.0:.4f},{plain / best[name, 4]:.4f}\n")
    (OUT / "measured_speed.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; torch "
        f"{torch.__version__}\n", encoding="utf8")


if __name__ == "__main__":
    main()
