"""Exercise 5: recall at 1 from images to captions on held-out combinations, for one-object
and two-object scenes apart, each set searched among its own captions."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from common import UNSEEN  # noqa: E402
from lab import clip_small  # noqa: E402

if __name__ == "__main__":
    model = clip_small.clip_model("learned")[0]
    for n in (1, 2):
        idx = [i for i, o in enumerate(UNSEEN.objects) if len(o) == n]
        caps = [UNSEEN.captions[i] for i in idx]
        with torch.no_grad():
            sim = model.embed_images(UNSEEN.images[idx]) @ model.embed_texts(caps).T
        hit = [caps[j] == caps[i] for i, j in enumerate(sim.argmax(1).tolist())]
        print(f"{n} object{'s' if n == 2 else ' '}: {len(idx)} scenes,"
              f" {len(set(caps))} captions, recall at 1 {100 * sum(hit) / len(hit):5.1f}%")
