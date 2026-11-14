import torch
from base_tc import base_transcoders
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.transcoder import attribution_graph, error_share, prune
from world import world_model, world_transcoders

shares = {}
model, w = world_model()
tcs = world_transcoders()
shares["world model"] = []
for p in [p for p in w.people if p in w.held][:10]:
    ids = w.prompt(w.two(p))
    g = attribution_graph(model, tcs, ids, w.tok.stoi[w.river_of[w.home[p]]])
    shares["world model"].append((error_share(g), prune(g).meta["features"]))
model, tok = base_model("base")
tcs, val = base_transcoders(), load_corpus("base").val
starts = torch.randint(len(val) - 17, (10,), generator=torch.Generator().manual_seed(4))
shares["BASE"] = []
for s in starts.tolist():  # ten held-out windows of 16 tokens, and the token that follows
    g = attribution_graph(model.eval(), tcs, val[s : s + 16][None], int(val[s + 16]))
    shares["BASE"].append((error_share(g), prune(g).meta["features"]))
for name, rows in shares.items():
    e = torch.tensor([r[0] for r in rows])
    n = [r[1] for r in rows]
    print(f"{name:12} error share: median {e.median():.2f}, from {e.min():.2f} to "
          f"{e.max():.2f}; features kept for 0.8: median {sorted(n)[4]}, up to {max(n)}")
