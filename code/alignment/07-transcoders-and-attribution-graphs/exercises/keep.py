"""Exercise 5: how many features a pruned graph keeps, for four thresholds, over the ten
held-out prompts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.transcoder import attribution_graph, prune  # noqa: E402
from world import world_model, world_transcoders  # noqa: E402

model, w = world_model()
tcs = world_transcoders()
graphs = []
for p in [p for p in w.people if p in w.held][:10]:
    ids = w.prompt(w.two(p))
    graphs.append(attribution_graph(model, tcs, ids, w.tok.stoi[w.river_of[w.home[p]]]))
for keep in (0.5, 0.8, 0.95, 0.99):
    n = sorted(prune(g, keep).meta["features"] for g in graphs)
    print(f"keep {keep:4.2f}: features kept, from {n[0]} to {n[-1]}, median {n[4]}")
