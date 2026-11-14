import json

from variants import SUITE, model

cache = {}  # request -> reply, kept from one run to the next


def evaluate(m, suite):
    """Ask only the requests the cache does not hold; grade every reply."""
    requests = [json.dumps(r) for r in suite.requests()]
    todo = [r for r in requests if r not in cache]
    for r, reply in zip(todo, m.respond([json.loads(r) for r in todo], suite.decoding),
                        strict=True):
        cache[r] = reply.text
    grades = [suite.grader.grade(item, cache[r]) for item, r in zip(suite.items, requests,
                                                                     strict=True)]
    return sum(g.passed for g in grades) / len(grades), len(todo)


for name in ("A", "B"):  # last week's version, then this week's
    score, asked = evaluate(model(name), SUITE)
    print(f"{name}  score {score:.3f}  model asked {asked} times")
