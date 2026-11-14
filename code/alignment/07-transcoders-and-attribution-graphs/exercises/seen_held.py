"""Exercise 6: the graphs of ten people seen in two-hop sentences and ten held out: the
influence of the person's embedding, of block 0's features at the last position, and the
error share."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.transcoder import attribution_graph, error_share, influence  # noqa: E402
from world import world_model, world_transcoders  # noqa: E402

model, w = world_model()
tcs = world_transcoders()
print("group      person embedding   block-0 features at the end   error share   (medians)")
for name, held in (("seen", False), ("held out", True)):
    rows = []
    for p in [p for p in w.people if (p in w.held) == held][:10]:
        ids = w.prompt(w.two(p))
        g = attribution_graph(model, tcs, ids, w.tok.stoi[w.river_of[w.home[p]]])
        inf = influence(g)
        T = ids.shape[1]
        person = inf[g.index(("embed", -1, 4, int(ids[0, 4])))].item()
        feats = sum(inf[i].item() for i, n in enumerate(g.nodes)
                    if n[0] == "feature" and n[1] == 0 and n[2] == T - 1)
        rows.append((person, feats, error_share(g)))
    med = torch.tensor(rows).median(0).values
    print(f"{name:9} {med[0]:17.3f}  {med[1]:28.3f}  {med[2]:12.3f}")
