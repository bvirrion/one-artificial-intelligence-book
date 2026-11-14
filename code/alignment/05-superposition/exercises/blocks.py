"""Exercise 5: s13's count for the neurons of every block of BASE."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from contexts import neuron_acts  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402

model, _ = base_model("base")
model.eval()
corpus = load_corpus("base")
print("block   median distinct tokens   neurons with 1   with 10 or more")
for block in range(4):
    acts, ids, _ = neuron_acts(model, corpus, block=block)
    flat, top = ids.reshape(-1), acts.topk(20, dim=0).indices
    tokens = torch.tensor([len(set(flat[top[:, j]].tolist())) for j in range(acts.shape[1])])
    print(f"{block:5d}   {tokens.median().item():22d}   {(tokens == 1).sum().item():14d}   "
          f"{(tokens >= 10).sum().item():15d}")
