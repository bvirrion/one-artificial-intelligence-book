"""Chart data: the eager model's 'yes' on the balanced probe, present objects and absent ones
by what they share with the scene, with the image and with a blank one (s02, s03)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import scenes, vlm  # noqa: E402
from post import load, probe_items  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
tok = vlm.vlm("stage2")[1]
feats, items = probe_items()
blank = vlm.encode(scenes.render([])[None]).expand(len(feats), -1, -1)
model = load("eager")
qs, idx = [q for _, q, _, _ in items], [i for i, *_ in items]
said = {k: vlm.answer(model, tok, f[idx], qs) for k, f in (("image", feats), ("blank", blank))}
with open(OUT / "shares.csv", "w", encoding="utf8") as f:
    f.write("object,image,blank\n")
    for shares in ("present", "colour", "shape", "nothing"):
        rate = {k: 100 * np.mean([s == "yes" for s, it in zip(v, items, strict=True)
                                  if it[3] == shares]) for k, v in said.items()}
        f.write(f"{shares},{rate['image']:.1f},{rate['blank']:.1f}\n")
