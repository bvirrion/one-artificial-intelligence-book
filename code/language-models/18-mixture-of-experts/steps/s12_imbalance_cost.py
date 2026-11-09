import sys
from pathlib import Path

import torch
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from moe import MOE, trained  # noqa: E402

corpus, g = load_corpus(), torch.Generator().manual_seed(0)
batches = [batch(corpus.val, 64, 16, g)[0] for _ in range(50)]  # 50 of 1,024 tokens
E, slots = 16, 1024 * 2  # 16 experts, two slots per token
print("one expert per device: a step waits for the busiest expert")
print("model, layer           busiest / mean load     slots dropped at capacity factor")
print("                       mean    worst            1.0      1.25     2.0")
for label, spec in (("balanced", MOE), ("no balancing", {**MOE, "aux_coef": 0.0})):
    model = trained(1, **spec)
    loads = [[] for _ in model.blocks]
    with torch.no_grad():
        for x in batches:
            model(x)
            for layer, block in enumerate(model.blocks):
                loads[layer].append(block.feed_forward.load * slots)  # slots per expert
    for layer, counts in enumerate(loads):
        counts = torch.stack(counts)  # (batches, experts)
        ratio = counts.max(1).values / (slots / E)
        dropped = [(counts - f * slots / E).clamp(min=0).sum(1).mean() / slots
                   for f in (1.0, 1.25, 2.0)]
        cells = "   ".join(f"{v:6.1%}" for v in dropped)
        name = f"{label}, layer {layer + 1}"
        print(f"{name:22s} {ratio.mean():5.2f}  {ratio.max():6.2f}          {cells}")
