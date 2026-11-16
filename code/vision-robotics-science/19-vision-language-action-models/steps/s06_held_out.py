"""The four pairs no demonstration showed: success per pair, and what went wrong in each
failure: no block moved, the named block moved the named way but not far enough or with a
neighbour, the named block moved another way, or another block moved most."""
from collections import Counter

import rollout
import vla


def kind(run):
    colour, way = run.moved_most
    if colour == "none":
        return "still"
    if colour == run.pair[0]:
        return "short" if way == run.pair[1] else "wrong way"
    return "other block"


model = vla.trained()
runs = rollout.episodes(model, vla.HELD_OUT)
for pair, share in rollout.per_pair(runs).items():
    missed = Counter(kind(r) for r in runs if r.pair == pair and not r.success)
    kinds = ("still", "short", "wrong way", "other block")
    told = ", ".join(f"{k} {missed[k]}" for k in kinds)
    print(f"{pair[0]:6s} {pair[1]:5s}: {share:4.0%}   failures: {told}")
print(f"held out overall: {rollout.rate(runs):.0%}")
