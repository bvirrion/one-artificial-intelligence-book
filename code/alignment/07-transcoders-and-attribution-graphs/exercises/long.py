"""Exercise 7: the world model trained ten times longer, 8,000 steps: the accuracies along
the way, and the graph of the chapter's prompt."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.transcoder import attribution_graph, error_share, influence  # noqa: E402
from world import world_model, world_transcoders  # noqa: E402

model, w = world_model(steps=8000)
print("step   loss   born  river  two-hop seen  two-hop held out")
for step, loss, born, river, seen, held in model.log[::10]:  # every 1,000 steps, and the last
    print(f"{step:4d}  {loss:.3f}  {born:.2f}   {river:.2f}  {seen:12.2f}  {held:16.2f}")
for steps in (800, 8000):
    model, w = world_model(steps=steps)
    tcs = world_transcoders(steps=steps)
    p = w.people[0]
    ids = w.prompt(w.two(p))
    answer = w.tok.stoi[w.river_of[w.home[p]]]
    with torch.no_grad():
        top = w.tok.words[model(ids)[0, -1].argmax().item()]
    g = attribution_graph(model, tcs, ids, answer)
    inf = influence(g)
    words = w.tok.decode(ids[0].tolist()).split(" ")
    print(f"{steps} steps: {p} -> {top}; error share {error_share(g):.3f}; top nodes:")
    for i in inf.argsort(descending=True)[:6].tolist():
        kind, block, pos, j = g.nodes[i]
        name = {"embed": "embed", "error": f"error {block}"}.get(kind, f"feature {block}.{j}")
        print(f"   {name:14} at {words[pos]!r:8} {inf[i].item():.3f}")
