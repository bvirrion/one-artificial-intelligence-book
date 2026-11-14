from collections import Counter

from lab.interp import run_with_cache
from world import world_model, world_transcoders

model, w = world_model()
tcs = world_transcoders()


def code(sentence, block, j):  # feature j of a block at the prompt's last position
    _, cache = run_with_cache(model, w.prompt(sentence), [f"mlp_in.{block}"])
    return tcs[block].encode(cache[f"mlp_in.{block}"][0, -1])[j].item()


for block, j in ((0, 127), (1, 113)):
    towns = [c for c in w.towns if code(w.river(c), block, j) > 0]
    people = Counter(w.river_of[w.home[p]] for p in w.people if code(w.two(p), block, j) > 0)
    print(f"feature {block}.{j}: on for 'The river of <town> is' with town in {towns}")
    n = sum(people.values())
    print(f"   rivers of the {n} two-hop prompts it is on for:", dict(people))
    print(f"   rivers of those towns: {sorted({w.river_of[c] for c in towns})}")
