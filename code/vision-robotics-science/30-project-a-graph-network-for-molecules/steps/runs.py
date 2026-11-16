"""The project's longer runs, cached in .lab-cache: the tuned baseline and the graph networks,
each trained in a child process on one thread, with its predictions for all 20,000 molecules.

    gaps() -> every molecule's gap; fingerprints() -> the baseline's inputs
    trees(lr, leaves) -> the baseline's model
    baseline(split, only="all") -> {"pred": [...], "params": ..., "valid": {...}}
    network(split, seed=0, **settings) -> {"pred": [...], "curve": [...], "seconds": ...}
    errors(run, split) -> absolute errors on that split's test molecules
"""
import json
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np
import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import molnet  # noqa: E402
import qm9  # noqa: E402

SOURCES = (Path(__file__), Path(qm9.__file__), Path(molnet.__file__), qm9.TABLE)
GRID = [(lr, leaves) for lr in (0.05, 0.1) for leaves in (15, 31)]
NET = {"layers": 4, "how": "sum", "pool": "both", "geo": False, "steps": 6000, "only": "all"}


@cache
def gaps():
    return np.array([m.gap for m in qm9.load()])


@cache
def fingerprints():
    return np.stack([qm9.fingerprint(m) for m in qm9.load()])


def chosen(split, only):
    """The training and validation indices of a split; `only` keeps a part of training:
    "small" keeps molecules of at most 8 heavy atoms and without fluorine."""
    train, valid, _ = qm9.split(split)
    if only == "small":
        mols = qm9.load()
        train = np.array([i for i in train if mols[i].n <= 8 and "F" not in mols[i].atoms])
    return train, valid


def trees(lr, leaves):
    """Gradient-boosted trees (Book 2, chapter 15); 32 bins suffice for counts this small."""
    return HistGradientBoostingRegressor(max_iter=1000, learning_rate=lr,
                                         max_leaf_nodes=leaves, max_bins=32,
                                         early_stopping=False, random_state=0)


def _stem(kind, settings):
    key = fingerprint(*SOURCES, sorted(settings.items()), torch.__version__)
    return f"vrs-qm9{kind}-{key}"


def _run(kind, settings):
    stem = _stem(kind, settings)
    command = [sys.executable, __file__, kind, json.dumps(settings)]
    where = cached_run(stem, command, (".json",))
    return json.loads((where / f"{stem}.json").read_text(encoding="utf8"))


def baseline(split, only="all"):
    return _run("trees", {"split": split, "only": only})


def network(split, seed=0, **changes):
    return _run("net", {**NET, **changes, "split": split, "seed": seed})


def errors(run, split):
    test = qm9.split(split)[2]
    return np.abs(np.array(run["pred"])[test] - gaps()[test])


def _trees(settings):
    train, valid = chosen(settings["split"], settings["only"])
    x, y = fingerprints(), gaps()
    scores, best = {}, None
    for lr, leaves in GRID:                    # tuned on validation only, never on the test
        model = trees(lr, leaves).fit(x[train], y[train])
        scores[f"{lr}/{leaves}"] = float(np.abs(model.predict(x[valid]) - y[valid]).mean())
        if best is None or scores[f"{lr}/{leaves}"] < best[0]:
            best = scores[f"{lr}/{leaves}"], [round(float(p), 5) for p in model.predict(x)], \
                [lr, leaves]
        del model
    return {"pred": best[1], "valid": scores, "params": best[2]}


def _net(settings):
    mols = qm9.load()
    train, valid = chosen(settings["split"], settings["only"])
    kw = {k: settings[k] for k in ("layers", "how", "pool", "geo")}
    net = molnet.fit([mols[i] for i in train], [mols[i] for i in valid], settings["steps"],
                     settings["seed"], **kw)
    atomic_save(net.state_dict(), cache_dir() / f"{_stem('net', settings)}.pt")
    pred = molnet.predict(net, mols, settings["geo"])
    return {"pred": [round(float(p), 5) for p in pred], "curve": net.curve}


if __name__ == "__main__":
    torch.set_num_threads(1)
    kind, settings = sys.argv[1], json.loads(sys.argv[2])
    begin = time.perf_counter()
    out = (_trees if kind == "trees" else _net)(settings)
    out["seconds"] = round(time.perf_counter() - begin, 1)
    atomic_json(out, cache_dir() / f"{_stem(kind, settings)}.json")
