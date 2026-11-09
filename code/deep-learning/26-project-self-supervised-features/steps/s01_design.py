import functools
import sys
from pathlib import Path

CHAPTERS = Path(__file__).resolve().parents[2]
CHAPTER_24 = CHAPTERS / "24-contrastive-learning" / "steps"
CHAPTER_25 = CHAPTERS / "25-non-contrastive-and-masked-learning" / "steps"
sys.path += [str(CHAPTER_24), str(CHAPTER_25)]

import torch  # noqa: E402
from lab.probe import linear_probe  # noqa: E402
from s01_views import textures  # noqa: E402
from s04_train import codes  # noqa: E402

COUNTS, SEEDS = (30, 100, 300, 1_000, 3_000), (0, 1, 2)
pool, _ = textures(10_000, seed=0)  # no labels are read from the pool
labelled_x, labelled_y = textures(3_000, seed=1)  # every label used for training
test_x, test_y = textures(3_000, seed=2)  # scored, never used to choose anything


def subset(n, seed):
    """The first n of a fixed shuffle of the labelled set: each holds the smaller ones."""
    return torch.randperm(3_000, generator=torch.Generator().manual_seed(seed))[:n]


def labels(n, seed):
    """The n labelled images of this seed, and their labels."""
    pick = subset(n, seed)
    return labelled_x[pick], labelled_y[pick]


def encode(f):
    """An encoder's features for the whole labelled set and the test set."""
    return codes(f, labelled_x), codes(f, test_x)


def curve(features):
    """{n: [probe accuracy per seed]}; features(n, seed) gives labelled and test features."""
    table = {}
    for n in COUNTS:
        for seed in SEEDS:
            train, test = features(n, seed)
            pick = subset(n, seed)
            accuracy = linear_probe(train[pick], labelled_y[pick], test, test_y)
            table.setdefault(n, []).append(accuracy)
    return table


def frozen(encoder_for_seed):
    """features(n, seed) for one fixed encoder per seed, computed once, used at every n."""
    features = functools.cache(lambda seed: encode(encoder_for_seed(seed)))
    return lambda n, seed: features(seed)


def control(features):
    """The same probe on 1,000 images with shuffled labels: it must score near chance."""
    train, test = features(1_000, 0)
    pick = subset(1_000, 0)
    order = torch.randperm(1_000, generator=torch.Generator().manual_seed(9))
    return linear_probe(train[pick], labelled_y[pick][order], test, test_y)


def accept(tables, controls, detectors):
    """The acceptance test, written before any method ran: the problems, if any."""
    baselines = ("pixels", "untrained encoder")
    problems = [f"no {b} baseline" for b in baselines if b not in tables]
    for name, table in tables.items():
        if sorted(table) != list(COUNTS) or min(map(len, table.values())) < len(SEEDS):
            problems.append(f"{name}: not every label count with {len(SEEDS)} seeds")
        if name not in controls:
            problems.append(f"{name}: no shuffled-label control")
        elif controls[name] >= 1 / 8 + 0.05:
            problems.append(f"{name}: shuffled labels score {controls[name]:.3f}, not chance")
    for name, readings in detectors.items():
        if min(readings) < 0.02:
            problems.append(f"{name}: collapse detector at {min(readings):.4f}")
    return problems


def show(name, table):
    """One row: the mean over seeds at each label count, then the widest gap between seeds."""
    means = "".join(f"{sum(v) / len(v):8.3f}" for v in table.values())
    print(f"{name:24s}{means}{max(max(v) - min(v) for v in table.values()):8.3f}")


HEADER = "labels:                 " + "".join(f"{n:8d}" for n in COUNTS) + "     gap"

if __name__ == "__main__":
    for seed in SEEDS:
        per_class = torch.bincount(labelled_y[subset(30, seed)], minlength=8).tolist()
        print(f"seed {seed}: the first 30 labels, per class {per_class}")
    print(f"pool {len(pool)} unlabelled, labelled {len(labelled_x)}, test {len(test_x)}")
    print("an empty table fails the acceptance test:", accept({}, {}, {}))
