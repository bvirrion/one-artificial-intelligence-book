import json
from dataclasses import asdict

from lab.harness import Decoding, fingerprint
from variants import SUITE, model

cache = {}


def key(m, item, request, decoding, seed):
    """Everything a reply depends on: weights, item, request, decoding, seed."""
    return fingerprint(m.id, item.id, json.dumps(request, sort_keys=True), asdict(decoding),
                       seed)


def evaluate(m, suite, seed=0):
    keys = [key(m, item, r, suite.decoding, seed)
            for item, r in zip(suite.items, suite.requests(), strict=True)]
    todo = [(k, r) for k, r in zip(keys, suite.requests(), strict=True) if k not in cache]
    replies = m.respond([r for _, r in todo], suite.decoding, seed=seed)
    cache.update((k, reply.text) for (k, _), reply in zip(todo, replies, strict=True))
    grades = [suite.grader.grade(item, cache[k]) for item, k in zip(suite.items, keys,
                                                                     strict=True)]
    return sum(g.passed for g in grades) / len(grades), len(todo)


a, b = model("A"), model("B")
print("model ids:", a.id, b.id)
hot = SUITE.replace(decoding=Decoding(temperature=0.7))
for m, suite, seed in ((a, SUITE, 0), (b, SUITE, 0), (b, SUITE, 0), (b, hot, 0), (b, hot, 1)):
    score, asked = evaluate(m, suite, seed)
    print(f"{m.name}  t={suite.decoding.temperature}  seed {seed}  score {score:.3f}"
          f"  model asked {asked} times")
