"""Weekend problem: ten graphs on the world model (held-out two-hop questions) and ten on
BASE (held-out windows of 16 tokens, the next token as the answer). For each: the features a
pruned graph keeps for 0.8 of the influence, the error share, and the most influential
feature turned off, its effect on the answer's logit predicted by the graph and measured."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from base_tc import base_transcoders  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.transcoder import (  # noqa: E402
    attribution_graph,
    error_share,
    influence,
    intervene,
    predicted_effect,
    prune,
)
from world import world_model, world_transcoders  # noqa: E402


def row(model, tcs, ids, answer):
    g = attribution_graph(model, tcs, ids, answer)
    inf = influence(g)
    feats = [i for i, n in enumerate(g.nodes) if n[0] == "feature"]
    top = max(feats, key=lambda i: inf[i].item())
    _, b, p, j = g.nodes[top]
    with torch.no_grad():
        clean = model(ids)[0, -1, answer].item()
    measured = intervene(model, tcs, ids, {(b, p, j): 0.0})[0, -1, answer].item() - clean
    return (prune(g).meta["features"], error_share(g), f"f{b}.{j}@{p}",
            predicted_effect(g, {(b, p, j): 0.0}), measured)


def show(name, rows):
    print(f"{name}\n  features kept   error share   top feature   off: predicted   measured")
    for kept, share, top, pred, meas in rows:
        print(f"{kept:15d}   {share:11.3f}   {top:>11}   {pred:14.2f}   {meas:8.2f}")


model, w = world_model()
tcs = world_transcoders()
show("world model", [row(model, tcs, w.prompt(w.two(p)), w.tok.stoi[w.river_of[w.home[p]]])
                     for p in [p for p in w.people if p in w.held][:10]])
model, tok = base_model("base")
tcs, val = base_transcoders(), load_corpus("base").val
starts = torch.randint(len(val) - 17, (10,), generator=torch.Generator().manual_seed(4))
show("BASE", [row(model.eval(), tcs, val[s : s + 16][None], int(val[s + 16]))
              for s in starts.tolist()])
