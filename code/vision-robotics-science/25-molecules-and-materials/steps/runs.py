"""Ch. 25's data and its longer runs, cached: 10,000 generated molecules with their exact
gaps, the two splits, the fingerprint baseline and the graph network on each.

    data() -> (graphs, gaps); canonical() -> each molecule's canonical string
    splits() -> {"random": (train, test), "scaffold": ..., "grouped": copies kept together}
    baseline(split, seed=0) -> the boosted trees' predictions on that split's test set
    trained(split, seed=0, steps=3000) -> mols.Net (cached)
"""
import json
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np
import torch
from lab import molgraphs
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mols  # noqa: E402

N, SEED = 10_000, 25
SOURCES = (Path(__file__), Path(mols.__file__), Path(molgraphs.__file__))


@cache
def data():
    return molgraphs.make_dataset(N, SEED)


@cache
def canonical():
    return [mols.canonical(g) for g in data()[0]]


def _grouped(names, seed=0, test=0.2):
    """A random split of whole groups of copies: every copy of a molecule on one side."""
    distinct = sorted(set(names))
    _, held = mols.random_split(len(distinct), seed, test)
    held = {distinct[k] for k in held}
    side = np.array([n in held for n in names])
    return np.flatnonzero(~side), np.flatnonzero(side)


@cache
def splits():
    graphs, _ = data()
    return {"random": mols.random_split(N), "scaffold": mols.scaffold_split(graphs),
            "grouped": _grouped(canonical())}


@cache
def _fingerprints():
    return np.stack([mols.fingerprint(g) for g in data()[0]])


def baseline(split, seed=0):
    train, test = splits()[split]
    x, y = _fingerprints(), data()[1]
    model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.1, random_state=seed)
    return model.fit(x[train], y[train]).predict(x[test])


def _stem(settings):
    return "vrs-mols-" + fingerprint(*SOURCES, sorted(settings.items()), torch.__version__)


def trained(split, seed=0, steps=3000):
    settings = {"split": split, "seed": seed, "steps": steps}
    stem = _stem(settings)
    cache_ = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    net = mols.Net()
    net.load_state_dict(torch.load(cache_ / f"{stem}.pt", weights_only=True))
    net.seconds = json.loads((cache_ / f"{stem}.json").read_text(encoding="utf8"))["seconds"]
    return net.eval()


def _fit(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    graphs, y = data()
    train, _ = splits()[settings["split"]]
    net = mols.fit([graphs[i] for i in train], y[train], settings["steps"], settings["seed"])
    stem = _stem(settings)
    atomic_save(net.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json({"seconds": time.perf_counter() - begin}, cache_dir() / f"{stem}.json")


if __name__ == "__main__":
    _fit(json.loads(sys.argv[1]))
