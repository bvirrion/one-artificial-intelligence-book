"""The image-blind baseline: the eager model's answers with a blank image, the background
only. Its 'yes' rates without the picture, and how many of its answers the picture changes."""
import numpy as np
from lab import scenes, vlm
from post import load, probe_items, yes_rates

if __name__ == "__main__":
    tok = vlm.vlm("stage2")[1]
    feats, items = probe_items()
    blank = vlm.encode(scenes.render([])[None]).expand(len(feats), -1, -1)
    model = load("eager")
    for label, f in (("with the image", feats), ("blank image", blank)):
        recall, invented = yes_rates(model, tok, f, items)
        print(f"{label:<15} 'yes' to present objects {recall:5.1f}%, to absent ones"
              f" {invented:5.1f}%")
    qs = [q for _, q, _, _ in items]
    seen = vlm.answer(model, tok, feats[[i for i, *_ in items]], qs)
    blind = vlm.answer(model, tok, blank[[i for i, *_ in items]], qs)
    changed = np.mean([a != b for a, b in zip(seen, blind, strict=True)])
    print(f"answers the image changes: {100 * changed:.1f}%")
