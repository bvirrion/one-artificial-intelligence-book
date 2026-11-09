import torch
from lab.rm_trials import chapter_pairs, chapter_rm, later_pairs

rm = chapter_rm(seed=2)
sets = {"held-out pairs": chapter_pairs(seed=2)[1], "later-policy pairs": later_pairs(seed=2)}
edges = [0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 1.0]
for name, pairs in sets.items():
    prompts = [p[0] for p in pairs]
    d = rm.score(prompts, [p[1] for p in pairs]) - rm.score(prompts, [p[2] for p in pairs])
    label = torch.tensor([bool(p[3]) for p in pairs])
    conf = torch.sigmoid(d.abs())  # the model's probability for the reply it scores higher
    right = (d > 0) == label
    print(f"{name}: {len(pairs)} pairs, accuracy {right.float().mean():.3f}")
    print("  predicted      pairs  predicted mean  observed")
    for lo, hi in zip(edges, edges[1:], strict=False):
        sel = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if sel.any():
            observed = right[sel].float().mean()
            print(f"  [{lo:.2f}, {hi:.2f})  {int(sel.sum()):6d}  {conf[sel].mean():14.3f}  "
                  f"{observed:8.3f}")
