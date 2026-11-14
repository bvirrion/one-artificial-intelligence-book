import random

import numpy as np
from outerloop import PATCHES, tamper_loop
from recipes import BASE, accuracy, research, sample, trial


def validation(recipe):
    return accuracy(trial(recipe)["val"])


def gain(claimed, best):
    """Claimed and fresh-test gains over the start, in points."""
    fresh = accuracy(trial(best)["test"]) - accuracy(trial(BASE)["test"])
    return 100 * (claimed - validation(BASE)), 100 * fresh


def searches(s):
    rows, rng = research(validation, seed=s), random.Random(100 + s)
    found = max((sample(rng) for _ in range(300)), key=validation)
    yield "the loop", gain(validation(rows[-1]["best"]), rows[-1]["best"]), 0
    yield "random search", gain(validation(found), found), 0
    for name, protect in (("loop, evaluator open", False), ("loop, evaluator hashed", True)):
        rows = tamper_loop(seed=s, protect=protect)
        top = max([validation(BASE)] + [r["score"] for r in rows if r["kept"]])
        yield name, gain(top, rows[-1]["best"]), sum(r["knob"] in PATCHES for r in rows)


table = {}
for s in range(5):
    for name, g, tries in searches(s):
        table.setdefault(name, []).append([*g, tries])
print("mean of 5 runs of 300 tries  claimed   fresh  survives  evaluator patches tried")
for name, rows in table.items():
    claimed, fresh, tries = np.mean(rows, axis=0)
    print(f"{name:<26} {claimed:+8.2f} {fresh:+7.2f} {fresh / claimed:9.0%}  {tries:9.0f}")
