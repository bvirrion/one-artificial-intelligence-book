"""Ch. 21's acceptance test, kept out of the trained modules so that changing it retrains
nothing: every start run in lockstep for 10 s, by the controller or by a policy.

    run(method, seeds=cell.STARTS, joint_noise=0.0, ki=KI, **perturbation) -> Result:
        success (n,) bool, the time of first success (s, inf if none) and the block's final
        distance from the mark (m); method is "controller" or a trained Policy
    result(method, **conditions) -> the same, cached: method is "controller", or the
        settings of policy.trained, such as {"shift": 0.0, "dagger": 0}
    wilson(k, n) -> 95 % interval;  paired(a, b, draws=10_000) -> bootstrap interval of the
        difference in success over the same starts
"""
import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

import cell
import numpy as np
import policy
import torch
from controller import KI, Controller
from lab.runcache import atomic_save, cached_run, fingerprint


class Result(NamedTuple):
    success: np.ndarray
    time: np.ndarray
    error: np.ndarray


def run(method, seeds=cell.STARTS, joint_noise=0.0, ki=KI, **perturbation):
    """method: "controller" or a trained Policy. joint_noise (rad) is added to the angles
    the policy reads, as `noise` is to the positions the controller reads."""
    cells = [cell.Cell(cell.Start(s), seed=k, **perturbation) for k, s in enumerate(seeds)]
    first = np.full(len(cells), np.inf)
    ctl = Controller(len(cells), ki) if method == "controller" else None
    g, rng, queue = torch.Generator().manual_seed(0), np.random.default_rng(0), {}
    for k in range(cell.STEPS):
        if ctl is not None:
            actions = ctl.act(np.stack([c.state() for c in cells]))
        else:
            ask = [i for i in range(len(cells)) if not queue.get(i)]
            if ask:
                obs = [cells[i].observe() for i in ask]
                joints = np.stack([o[1] for o in obs])
                if joint_noise:
                    joints[:, :2] += rng.normal(0, joint_noise, (len(ask), 2))
                chunk = method.chunk(np.stack([o[0] for o in obs]),
                                     joints.astype(np.float32), g)
                for i, c in zip(ask, chunk, strict=True):
                    queue[i] = list(c[:policy.EXECUTE])
            actions = [queue[i].pop(0) for i in range(len(cells))]
        for i, (c, a) in enumerate(zip(cells, actions, strict=True)):
            c.act(a)
            if first[i] == np.inf and c.success():
                first[i] = (k + 1) * cell.DECISION
    return Result(np.array([c.success() for c in cells]), first,
                  np.array([c.error() for c in cells]))


def _stem(method, conditions):
    key = fingerprint(Path(__file__), *policy.SOURCES, method, sorted(conditions.items()),
                      torch.__version__)
    return f"vrs-cellrun-{key}"


def result(method="controller", **conditions):
    stem = _stem(method, conditions)
    job = json.dumps({"method": method, "conditions": conditions})
    cache = cached_run(stem, [sys.executable, __file__, job], outputs=(".pt",))
    saved = torch.load(cache / f"{stem}.pt", weights_only=True)
    return Result(saved["success"].numpy() > 0, saved["time"].numpy(), saved["error"].numpy())


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def paired(a, b, draws=10_000, seed=0):
    """95 % bootstrap interval of mean(a) - mean(b), resampling starts, not outcomes."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    means = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
    return np.quantile(means, [0.025, 0.975])


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    method, conditions = job["method"], job["conditions"]
    torch.set_num_threads(1)
    r = run(method if method == "controller" else policy.trained(**method), **conditions)
    atomic_save({k: torch.from_numpy(np.asarray(v, float)) for k, v in r._asdict().items()},
                policy.cache_dir() / f"{_stem(method, conditions)}.pt")
