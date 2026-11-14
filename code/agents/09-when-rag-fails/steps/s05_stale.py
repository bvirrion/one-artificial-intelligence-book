import random

import numpy as np
from cases import WORLD, changed
from lab.rag import Chunk, Store
from lab.reader import answer_many, load


def as_chunk(fact, date):
    text = fact.passage()
    return Chunk(f"{fact.town}/{fact.relation}", 0, len(text), text, {"date": date})


model, _ = load()
rng = random.Random(5)  # this month's elections: a fifth of the towns have a new mayor
moved = {k: changed(f, rng) for k, f in enumerate(WORLD)
         if f.relation == "mayor" and rng.random() < 0.2}
now = [moved.get(k, f) for k, f in enumerate(WORLD)]
index = Store()
index.add([as_chunk(f, "2026-10") for f in WORLD])  # built last month


def ask(facts, pick=lambda hits: hits):
    hits = [pick(index.search(f.question(), 3, mode="lexical")) for f in facts]
    return answer_many(model, [(f.question(), [c.text for c in h])
                               for f, h in zip(facts, hits, strict=True)])


mayors = [k for k, f in enumerate(WORLD) if f.relation == "mayor"]
for label, ks in (("new mayor", [k for k in mayors if k in moved]),
                  ("same mayor", [k for k in mayors if k not in moved])):
    replies = ask([now[k] for k in ks])
    pairs = list(zip(replies, ks, strict=True))
    right = np.mean([r.text == now[k].value for r, k in pairs])
    old = np.mean([r.text == WORLD[k].value for r, k in pairs])
    print(f"{len(ks):3} towns, {label:10}: right today {right:.3f}, "
          f"last month's {old:.3f}")
