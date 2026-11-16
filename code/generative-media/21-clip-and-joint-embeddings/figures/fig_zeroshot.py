"""Chart data: what the trained model gets right without labels, on held-out combinations:
zero-shot shape and colour, and the two relation tests of s08, each with its chance level."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from common import SEEN, UNSEEN, zero_shot  # noqa: E402
from lab import clip_small  # noqa: E402
from s08_relations import swapped, turned  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
model = clip_small.clip_model()[0]
rows = [("shape", zero_shot(model, UNSEEN, "shape", "a {}"), 25.0),
        ("colour", zero_shot(model, UNSEEN, "colour", "a {}"), 100 / 6)]
two = [i for i, o in enumerate(SEEN.objects) if len(o) == 2]
caps = [SEEN.captions[i] for i in two]
with torch.no_grad():
    img = model.embed_images(SEEN.images[two])
    true = (img * model.embed_texts(caps)).sum(1)
    for label, fn in (("relation turned", turned), ("objects swapped", swapped)):
        other = (img * model.embed_texts([fn(c) for c in caps])).sum(1)
        rows.append((label, 100 * float((true > other).float().mean()), 50.0))
with open(OUT / "zeroshot.csv", "w", encoding="utf8") as f:
    f.write("test,accuracy,chance\n")
    for name, acc, chance in rows:
        f.write(f"{name},{acc:.1f},{chance:.1f}\n")
