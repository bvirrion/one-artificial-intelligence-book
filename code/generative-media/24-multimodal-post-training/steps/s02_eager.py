"""Stage 2 fine-tuned on 'eager' questions: three in four ask about an object in the picture,
as people's questions do. The balanced probe again, then each absent object by what it shares
with the scene: its colour, its shape, or nothing."""
import numpy as np
from lab import vlm
from post import load, probe_items, run, yes_rates

if __name__ == "__main__":
    tok = vlm.vlm("stage2")[1]
    feats, items = probe_items()
    for name in ("stage2", "eager"):
        recall, invented = yes_rates(load(name), tok, feats, items)
        print(f"{name:<7} 'yes' to present objects {recall:5.1f}%, to absent ones"
              f" {invented:5.1f}%")
    model = load("eager")
    said = vlm.answer(model, tok, feats[[i for i, *_ in items]], [q for _, q, _, _ in items])
    for shares in ("colour", "shape", "nothing"):
        yes = [s == "yes" for s, it in zip(said, items, strict=True) if it[3] == shares]
        print(f"absent, shares {shares:<8} {len(yes):3d} questions"
              f"  'yes' {100 * np.mean(yes):5.1f}%")
    print(f"eager run: {run('eager')['seconds'] / 60:.1f} min")
