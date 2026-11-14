from collections import Counter

import torch
from lab.transcoder import attribution_graph
from world import world_model, world_transcoders

model, w = world_model()
tcs = world_transcoders()
p = w.people[0]  # held out: no training sentence joins p to a river
s = w.two(p)
ids, answer = w.prompt(s), w.tok.stoi[s.split(" ")[-2]]
g = attribution_graph(model, tcs, ids, answer)  # attention and norm scales frozen
print("prompt:", w.tok.decode(ids[0].tolist()), "->", w.tok.words[answer])
print("nodes:", dict(Counter(kind for kind, *_ in g.nodes)))
print(f"edges with a nonzero weight: {int((g.A.abs() > 1e-6).sum())}")
with torch.no_grad():
    logit = model(ids)[0, -1, answer].item()
direct = g.A[g.target]
print(f"answer logit {logit:.4f}; the edges into it {direct.sum():.4f} "
      f"+ constant {g.bias[g.target]:.4f} = {direct.sum() + g.bias[g.target]:.4f}")
