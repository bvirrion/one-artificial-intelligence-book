import torch
from lab.interp import run_with_cache
from lab.transcoder import attribution_graph, intervene, predicted_effect
from world import world_model, world_transcoders

model, w = world_model()
tcs = world_transcoders()


def last_codes(ids):  # block 0's codes at the last position
    _, cache = run_with_cache(model, ids, ["mlp_in.0"])
    return tcs[0].encode(cache["mlp_in.0"][0, -1])


p = w.people[0]
ids = w.prompt(w.two(p))
T, answer = ids.shape[1], w.tok.stoi[w.river_of[w.home[p]]]
g = attribution_graph(model, tcs, ids, answer)
with torch.no_grad():
    clean = model(ids)[0, -1]
off = intervene(model, tcs, ids, {(0, T - 1, 127): 0.0})[0, -1]
print(f"feature 0.127 off: answer logit {clean[answer]:.2f} -> {off[answer]:.2f} (graph "
      f"predicts {predicted_effect(g, {(0, T - 1, 127): 0.0}):+.2f}); top word "
      f"{w.tok.words[off.argmax()]}")
print("every block-0 code at the last position set to another town's:")
for p in [p for p in w.people if p in w.held][:10]:
    ids = w.prompt(w.two(p))
    other = w.towns[(w.towns.index(w.home[p]) + 3) % len(w.towns)]  # on another river
    new, now = last_codes(w.prompt(w.river(other))), last_codes(ids)
    swap = {(0, T - 1, j): new[j].item() for j in range(tcs[0].m) if new[j] or now[j]}
    top = w.tok.words[intervene(model, tcs, ids, swap)[0, -1].argmax()]
    print(f"  {p:6} born in {w.home[p]:6} ({w.river_of[w.home[p]]:5}); codes of {other:6} "
          f"({w.river_of[other]:5}): answers {top}")
