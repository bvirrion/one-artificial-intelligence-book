"""Exercise 2: the shop's pipeline with cheap stand-in steps, run through the cache of
step s04 after one change at a time: which steps run again."""
import tempfile

import numpy as np
from pipekit import Cache, Step, run, said


def world(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1_000, 500), rng.integers(0, 50, 500)


def build(orders, log):
    return np.column_stack([orders, log])


def build_refactored(orders, log):  # the same columns, written another way
    return np.stack([orders, log], axis=1)


def labels(orders, kinds):
    return np.isin(orders % 5, kinds)


def split(orders, train_end):
    i = np.arange(len(orders))
    return i < train_end, (i >= train_end) & (i < train_end + 50), i >= train_end + 50


def train(matrix, y, rows, trees):
    return float(matrix[rows].sum() + 3 * y[rows].sum()) * trees


def threshold(model, matrix, y, orders, rows, blocked_good):
    return round(model % 1 + blocked_good / 100, 3)


def evaluate(model, matrix, y, orders, rows, t, blocked_good):
    return {"score": round(model * t, 3)}


def register(model, t, report):
    return {"model": model, "t": t, **report}


def pipeline(seed=0, kinds=(1, 4), train_end=300, trees=100, blocked_good=25, fn=build):
    rows = ("train_rows", "val_rows", "test_rows")
    return [Step("world", world, (), ("orders", "log"), {"seed": seed}),
            Step("features", fn, ("orders", "log"), ("matrix",)),
            Step("labels", labels, ("orders",), ("y",), {"kinds": kinds}),
            Step("split", split, ("orders",), rows, {"train_end": train_end}),
            Step("train", train, ("matrix", "y", "train_rows"), ("model",), {"trees": trees}),
            Step("threshold", threshold, ("model", "matrix", "y", "orders", "val_rows"),
                 ("t",), {"blocked_good": blocked_good}),
            Step("evaluate", evaluate, ("model", "matrix", "y", "orders", "test_rows", "t"),
                 ("report",), {"blocked_good": blocked_good}),
            Step("register", register, ("model", "t", "report"), ("version",))]


CHANGES = {"nothing": {}, "200 trees": {"trees": 200}, "train on 250 days": {"train_end": 250},
           "features refactored, same output": {"fn": build_refactored},
           "a new label (kind 4 only)": {"kinds": (4,)}, "another world seed": {"seed": 1}}
with tempfile.TemporaryDirectory() as tmp:
    cache = Cache(tmp)
    run(pipeline(), cache)
    for what, change in CHANGES.items():
        _, ran = run(pipeline(**change), Cache(tmp))
        print(f"{what:34s} ran: {said(ran, pipeline())}")
