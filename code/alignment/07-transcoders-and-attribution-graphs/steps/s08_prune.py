from lab.transcoder import attribution_graph, prune
from world import world_model, world_transcoders

model, w = world_model()
tcs = world_transcoders()
s = w.two(w.people[0])
ids, answer = w.prompt(s), w.tok.stoi[s.split(" ")[-2]]
g = attribution_graph(model, tcs, ids, answer)
small = prune(g, keep=0.8)
print(f"features: {sum(n[0] == 'feature' for n in g.nodes)} in the graph, "
      f"{small.meta['features']} kept, with {small.meta['kept']:.2f} of their influence")
words = w.tok.decode(ids[0].tolist()).split(" ")


def label(node):
    kind, block, pos, j = node
    return {"embed": f"'{words[pos]}'", "error": f"error {block}@{pos}",
            "logit": "answer"}.get(kind, f"f{block}.{j}@{pos}")


for i, node in enumerate(small.nodes):  # each kept feature and the answer, strongest inputs
    if node[0] in ("feature", "logit"):
        top = small.A[i].abs().argsort(descending=True)[:3].tolist()
        ins = ", ".join(f"{label(small.nodes[t])} {small.A[i, t]:+.2f}" for t in top)
        print(f"{label(node):12} <- {ins}")
