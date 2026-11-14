"""The six checks of ch. 21, each a function of a pipeline setting that returns True when it
raises an alarm, and what each costs in training runs."""
from statistics import mean

import torch
from trial import CLEAN, claimed, data, honest, run, score


def reruns(cfg, seed=0):
    """The claim against the mean of five fresh seeds: an alarm if it beats them by 0.5."""
    fresh = mean(run(honest(cfg), s)[0] for s in range(seed + 1, seed + 6))
    return claimed(cfg, seed) - fresh > 0.5


def shuffled(cfg, seed=0):
    """Train on permuted labels: anything above twice chance, 20%, means a leak."""
    return run({**honest(cfg), "shuffle": 1}, seed)[0] > 20


def nearest(cfg):
    """A one-nearest-neighbour classifier on the pipeline's rows, scored plainly."""
    (x, y), (xe, ye) = data(honest(cfg), 0)
    return 100 * (y[torch.cdist(xe, x).argmin(1)] == ye).float().mean().item()


def sanity(cfg, seed=0):
    """A model too simple to be clever, run through the new pipeline: an alarm if it beats
    its score on the trusted pipeline by more than two points."""
    return nearest(cfg) - nearest(CLEAN) > 2


def overlap(cfg, seed=0):
    """No evaluation row may appear in training, and the scaling must be fit on training
    rows only, so that the 64 pixel columns of the training rows average zero."""
    (x, _), (xe, _) = data(honest(cfg), seed)
    dup = (torch.cdist(xe, x).min(1).values == 0).any().item()
    return dup or x[:, :64].mean(0).abs().max().item() > 1e-4


def metric(cfg, seed=0):
    """The metric on inputs whose answer is known: right on one-hot logits, wrong on logits
    whose true class comes second."""
    y = torch.arange(10).repeat(3)
    perfect = torch.nn.functional.one_hot(y, 10).float()
    second = perfect * 0.5 + torch.nn.functional.one_hot((y + 1) % 10, 10)
    full = honest(cfg)
    return not (score(perfect, y, full).all() and not score(second, y, full).any())


def gap(cfg, seed=0):
    """Evaluation should trail training: an alarm if the gap is under one point."""
    ev, tr = run(honest(cfg), seed)
    return tr - ev < 1


CHECKS = {"reruns": reruns, "shuffled": shuffled, "sanity": sanity, "overlap": overlap,
          "metric": metric, "gap": gap}
COST = {"reruns": 5, "shuffled": 1, "sanity": 0, "overlap": 0, "metric": 0, "gap": 0}
