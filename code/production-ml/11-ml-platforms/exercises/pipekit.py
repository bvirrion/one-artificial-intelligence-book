"""Chapter 11's orchestrator without the shop: steps, their order, fingerprints, the
cache and the run (from step s06), for exercises that need many cheap runs."""
import hashlib
import inspect
import json
import pickle
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Step:
    """One step of a pipeline: the artefacts it reads, those it writes, and how."""
    name: str
    fn: object
    inputs: tuple = ()
    outputs: tuple = ()
    params: dict = field(default_factory=dict)



def order(steps):
    """The steps in an order where each runs after the steps that write its inputs."""
    maker = {out: s.name for s in steps for out in s.outputs}
    for s in steps:
        missing = [i for i in s.inputs if i not in maker]
        if missing:
            raise ValueError(f"{s.name} reads {missing}, which no step writes")
    graph = {s.name: {maker[i] for i in s.inputs} for s in steps}
    try:
        names = list(TopologicalSorter(graph).static_order())
    except CycleError as e:
        raise ValueError("cycle: " + " -> ".join(e.args[1])) from None
    by_name = {s.name: s for s in steps}
    return [by_name[n] for n in names]


def fingerprint(x):
    """A short hash of an artefact's content: equal content, equal fingerprint."""
    if isinstance(x, pd.DataFrame):
        data = pd.util.hash_pandas_object(x).to_numpy().tobytes()
        data += str(list(x)).encode()
    elif isinstance(x, np.ndarray):
        data = x.tobytes() + str(x.dtype).encode()
    else:
        data = json.dumps(x, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()[:12]


class Cache:
    """Step outputs on disk, keyed by what the step is and what it read."""

    def __init__(self, root):
        self.root = Path(root)

    def key(self, s, fps):
        what = [s.name, inspect.getsource(s.fn), s.params, [fps[i] for i in s.inputs]]
        text = json.dumps(what, sort_keys=True, default=str).encode()
        return hashlib.sha256(text).hexdigest()[:16]

    def get(self, key):
        path = self.root / f"{key}.pkl"
        return pickle.loads(path.read_bytes()) if path.exists() else None

    def put(self, key, value):
        (self.root / f"{key}.pkl").write_bytes(pickle.dumps(value))


def run(steps, cache):
    """Run the steps in order; a step whose key is in the cache is read back instead."""
    store, fps, ran = {}, {}, []
    for s in order(steps):
        key = cache.key(s, fps)
        hit = cache.get(key)
        if hit is None:
            out = s.fn(*(store[i] for i in s.inputs), **s.params)
            out = out if len(s.outputs) > 1 else (out,)
            hit = (out, [fingerprint(x) for x in out])
            cache.put(key, hit)
            ran.append(s.name)
        store |= dict(zip(s.outputs, hit[0], strict=True))
        fps |= dict(zip(s.outputs, hit[1], strict=True))
    return store, ran


def said(ran, steps):
    """Which steps ran, in a few words."""
    return "all" if len(ran) == len(steps) else ", ".join(ran) or "nothing"


