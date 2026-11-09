import sys
import time
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from nar import PROMPT, N, sample_ar  # noqa: E402

model, tok = base_model("base")
model.eval()
g = torch.Generator().manual_seed(3)
prompts, _ = batch(load_corpus().val, PROMPT, 16, g)  # 16 prompts of 16 tokens


def fastest(fn, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


writing = fastest(lambda: sample_ar(model, prompts, g=g))  # one pass a token
window = torch.cat([prompts, prompts, prompts], 1)  # 48 tokens: prompt and answer
with torch.no_grad():
    reading = fastest(lambda: model(window))
print(f"{N} tokens after each of 16 prompts: {N} passes, one after another")
print(f"  laptop: writing them {1000 * writing:.0f} ms,"
      f" reading 48 tokens once {1000 * reading:.1f} ms")
print(f"  writing costs {writing / reading:.0f} passes of the full window")
