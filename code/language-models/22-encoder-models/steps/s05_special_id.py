import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from encoder import IGNORE, MASK, bidirectional, mask_tokens  # noqa: E402
from harness import mlm_weights  # noqa: E402

THE = 259  # ' the', 2.65 % of the corpus's tokens
corpus = load_corpus()
print("500 steps each; 256 validation windows corrupted at 15 %, scored by target")
print("  mask written as     fill accuracy   target ' the'   every other target")
for name, mask_id in (("reserved id 527", MASK), ("' the', id 259", THE)):
    model = bidirectional(base_model("base")[0])
    options = {} if mask_id == MASK else {"mask_id": mask_id}
    model.load_state_dict(mlm_weights(steps=500, **options))
    model.eval()
    g = torch.Generator().manual_seed(6)
    x, _ = batch(corpus.val, 64, 256, g)
    inputs, labels = mask_tokens(x, 0.15, g, mask_id)
    with torch.no_grad():
        right = model(inputs).argmax(-1) == labels
    chosen = labels != IGNORE
    the = chosen & (labels == THE)
    rest = chosen & (labels != THE)
    share = [right[where].float().mean().item() for where in (chosen, the, rest)]
    print(f"  {name:18s} {share[0]:13.3f} {share[1]:15.3f} {share[2]:20.3f}")
