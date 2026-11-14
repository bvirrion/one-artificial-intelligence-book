import torch
from base_tc import base_transcoders
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.transcoder import (
    attribution_graph,
    error_share,
    influence,
    intervene,
    predicted_effect,
    prune,
    transcoder_report,
)

model, tok = base_model("base")
model.eval()
tcs = base_transcoders(m=1024, k=16)  # one per block, cached: a few minutes each
r = transcoder_report(model, tcs, load_corpus("base").val)
for b in tcs:
    print(f"block {b}: FVU {r['fvu'][b]:.3f}  dead {r['dead'][b]:.3f}")
print(f"loss: clean {r['loss_clean']:.3f}, all four replaced {r['loss_replaced']:.3f}, "
      f"all four mean-ablated {r['loss_ablated']:.3f}; recovered {r['loss_recovered']:.3f}")
ids = torch.tensor([tok.encode("The proof in the coming chap")])
answer = tok.encode("ter")[0]
g = attribution_graph(model, tcs, ids, answer)
small = prune(g, keep=0.8)
print(f"graph of 'The proof in the coming chap' -> 'ter': {len(g.nodes)} nodes, "
      f"{small.meta['features']} features kept for 0.8 of the influence")
print(f"error nodes' share of the influence: {error_share(g):.3f}")
inf = influence(g)
top = max((i for i, n in enumerate(g.nodes) if n[0] == "feature"), key=lambda i: inf[i])
_, b, p, j = g.nodes[top]
with torch.no_grad():
    clean = model(ids)[0, -1, answer].item()
off = intervene(model, tcs, ids, {(b, p, j): 0.0})[0, -1, answer].item() - clean
print(f"most influential feature, {b}.{j} at position {p}, turned off: logit of 'ter' "
      f"{predicted_effect(g, {(b, p, j): 0.0}):+.2f} predicted, {off:+.2f} measured")
