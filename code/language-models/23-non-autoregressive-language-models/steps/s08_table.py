import sys
import time
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import nar_model  # noqa: E402
from nar import PROMPT, mask_predict, repeats, sample_ar, score  # noqa: E402

scorer = base_model("base")[0].eval()
model = nar_model()
prompts, _ = batch(load_corpus().val, PROMPT, 64, torch.Generator().manual_seed(3))


def timed(fn):  # the fastest of two runs, and the result
    best = float("inf")
    for _ in range(2):
        start = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - start)
    return best, out


def g():
    return torch.Generator().manual_seed(5)


runs = [(f"{k} pass{'es' if k > 1 else ''}",
         lambda k=k: mask_predict(model, prompts, k, temperature=1.0, g=g()))
        for k in (1, 2, 4, 8, 16, 32)]
runs.append(("base model", lambda: sample_ar(scorer, prompts, g=g())))
print("64 samples of 32 tokens, sampled   laptop s   loss   distinct bigrams")
for name, fn in runs:
    seconds, cont = timed(fn)
    print(f"  {name:12s} {seconds:23.2f} {score(scorer, prompts, cont).mean():6.3f}"
          f" {repeats(cont)[1]:10.3f}")
