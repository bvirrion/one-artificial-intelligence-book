import time

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import generate_cached
from lab.speculative import ModelDraft, speculative_generate

torch.set_num_threads(1)
target, tok = base_model()
draft, _ = base_model("small")
val = load_corpus("base").val
PROMPTS = [val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]
KS = (1, 2, 3, 4, 6)


class TimedDraft(ModelDraft):
    """The draft, with a stopwatch on its calls."""
    seconds = 0.0

    def propose(self, *args):
        start = time.perf_counter()
        proposal = super().propose(*args)
        TimedDraft.seconds += time.perf_counter() - start
        return proposal


def run(k):
    """Generate 96 tokens after each prompt: plainly (k=None) or with speculation of length k, draft included."""
    for ids in PROMPTS:
        if k is None:
            generate_cached(target, ids, 96, temperature=0)
        else:
            speculative_generate(target, TimedDraft(draft), ids, 96, k, temperature=0)


best = {k: float("inf") for k in (None, *KS)}
for r in range(4):  # one warm-up round, then the best of three; every setting takes its turn in each round
    for k in best:
        TimedDraft.seconds, start = 0.0, time.perf_counter()
        run(k)
        if r:  # the report leaves out the time spent in the draft
            best[k] = min(best[k], 1000 * (time.perf_counter() - start - TimedDraft.seconds) / (96 * len(PROMPTS)))
print(f"plain decoding: {best[None]:.3f} ms per token")
print("speculation, time in the target only:")
for k in KS:
    print(f"k = {k}: {best[k]:.3f} ms per token, speed-up {best[None] / best[k]:.2f}")
