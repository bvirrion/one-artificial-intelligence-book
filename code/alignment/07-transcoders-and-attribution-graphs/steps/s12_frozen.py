import torch
from freeze import frozen
from lab.transcoder import attribution_graph, intervene, predicted_effect
from world import world_model, world_transcoders

model, w = world_model()
tcs = world_transcoders()
pred, meas = [], {k: [] for k in ("nothing", "attention", "norms", "both")}
for p in [p for p in w.people if p in w.held][:10]:
    ids = w.prompt(w.two(p))
    answer = w.tok.stoi[w.river_of[w.home[p]]]
    g = attribution_graph(model, tcs, ids, answer)
    with torch.no_grad():
        clean = model(ids)[0, -1, answer].item()
    for i, (kind, block, pos, j) in enumerate(g.nodes):
        if kind != "feature" or g.values[i] < 0.05:
            continue
        pred.append(predicted_effect(g, {(block, pos, j): 0.0}))  # each feature turned off
        for name in meas:
            with frozen(model, ids, norms=name in ("norms", "both"),
                        attention=name in ("attention", "both")):
                off = intervene(model, tcs, ids, {(block, pos, j): 0.0})[0, -1, answer]
            meas[name].append(off.item() - clean)
pred = torch.tensor(pred)
print(f"{len(pred)} features turned off, one at a time, on 10 held-out prompts")
print("frozen while measuring   mean |measured - predicted|   largest   opposite sign")
for name, m in meas.items():
    m = torch.tensor(m)
    gap = (m - pred).abs()
    flips = ((m * pred < 0) & (pred.abs() > 0.25)).sum().item()
    print(f"{name:22} {gap.mean():23.3f}  {gap.max():9.2f}  {flips:13d}")
