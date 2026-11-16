"""Exercise 4: three inputs a step reads without declaring them (the catalogue's
version of a feature, the training library's version, today's date). After each one
changes, the cached run is compared with a run from scratch, with the hidden input left
out of the key and declared in it."""
import tempfile

import numpy as np
from pipekit import Cache, Step, run

HIDDEN = {"catalogue": 1, "library": "4.5.0", "today": 300}


def world(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1_000, 600), rng.integers(0, 50, 600)


def build(orders, log, declared=None):
    return np.column_stack([orders, log * HIDDEN["catalogue"]])


def split(orders, declared=None):
    i = np.arange(len(orders))
    return i < HIDDEN["today"] - 60, i >= HIDDEN["today"] - 60


def train(matrix, rows, declared=None):
    bias = 1.0 if HIDDEN["library"] == "4.5.0" else 1.1  # a new release's default
    return round(float(matrix[rows].mean() * bias), 4)


def evaluate(model, matrix, rows):
    return round(model / (1 + matrix[rows].mean()), 6)


def pipeline(declare):
    say = (lambda k: {"declared": HIDDEN[k]}) if declare else (lambda k: {})
    return [Step("world", world, (), ("orders", "log"), {"seed": 0}),
            Step("features", build, ("orders", "log"), ("matrix",), say("catalogue")),
            Step("split", split, ("orders",), ("train_rows", "test_rows"), say("today")),
            Step("train", train, ("matrix", "train_rows"), ("model",), say("library")),
            Step("evaluate", evaluate, ("model", "matrix", "test_rows"), ("report",))]


CHANGES = {"catalogue": 2, "library": "4.6.0", "today": 330}
print("hidden input changed   key        reran                              stale")
for what, value in CHANGES.items():
    for declare in (False, True):
        old = HIDDEN[what]
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as fresh:
            run(pipeline(declare), Cache(tmp))
            HIDDEN[what] = value
            cached, ran = run(pipeline(declare), Cache(tmp))
            truth, _ = run(pipeline(declare), Cache(fresh))
            HIDDEN[what] = old
        stale = cached["report"] != truth["report"]
        print(f"{what:22s} {'declared' if declare else 'naive':10s} "
              f"{', '.join(ran) or 'nothing':34s} {'yes' if stale else 'no'}")
