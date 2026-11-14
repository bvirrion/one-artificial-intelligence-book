from lab.transcoder import attribution_graph, error_share, influence
from world import world_model, world_transcoders

model, w = world_model()
tcs = world_transcoders()
s = w.two(w.people[0])
ids, answer = w.prompt(s), w.tok.stoi[s.split(" ")[-2]]
g = attribution_graph(model, tcs, ids, answer)
inf = influence(g)  # every path's weight, summed, from each node to the answer
words = w.tok.decode(ids[0].tolist()).split(" ")
print("node            at word     influence  direct edge to the answer")
for i in inf.argsort(descending=True)[:10].tolist():
    kind, block, pos, j = g.nodes[i]
    name = {"feature": f"feature {block}.{j}", "error": f"error {block}"}.get(kind, kind)
    print(f"{name:15} {words[pos]!r:10} {inf[i]:9.3f}  {g.A[g.target, i]:9.2f}")
print(f"error nodes' share of the influence: {error_share(g):.3f}")
