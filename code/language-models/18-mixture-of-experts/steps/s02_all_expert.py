import sys
from pathlib import Path

import torch
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from moe import run, trained  # noqa: E402

soft = {"experts": 16, "top_k": 16, "aux_coef": 0.0, "hidden": 128}  # all, for every token
print("feed-forward                     parameters   val    laptop ms per step")
for label, spec in (("dense, hidden 256", {"ff_mult": 4}),
                    ("dense, hidden 2048", {"ff_mult": 32}),
                    ("16 experts of 128, all mixed", soft)):
    r = run(1, **spec)
    ms = 1000 * r["seconds"] / 1500
    print(f"{label:30s} {r['parameters']:10,}   {r['val']:.3f}   {ms:6.1f}")
g = torch.Generator().manual_seed(0)
model, x = trained(1, **soft), batch(load_corpus().val, 64, 16, g)[0]
probs = []
for block in model.blocks:
    block.feed_forward.register_forward_pre_hook(
        lambda m, inp: probs.append(m.router(inp[0]).softmax(-1).flatten(0, 1)))
with torch.no_grad():
    model(x)
for layer, p in enumerate(probs):
    two = p.topk(2, dim=-1).values.sum(-1).mean()
    print(f"layer {layer + 1}: the largest weight averages {p.max(-1).values.mean():.2f},"
          f" the largest two {two:.2f} (1/16 = 0.06 if even)")
