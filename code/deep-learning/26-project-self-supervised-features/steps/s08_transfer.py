import functools
import json
import sys

import torch
from lab.nets import small_resnet
from lab.probe import linear_probe
from lab.runcache import cached_run, fingerprint
from s01_design import CHAPTERS, HEADER, curve, labelled_x, labels, show, test_x, test_y

SCRIPT = CHAPTERS / "21-transfer-learning" / "source_task.py"
STEM = f"dl21-source-40-{fingerprint(SCRIPT)}"  # chapter 21's run, read from the lab cache


@functools.cache
def network():
    """Chapter 21's ResNet-8 without its last layer (64 numbers), and its images' scaling."""
    cache = cached_run(STEM, [sys.executable, str(SCRIPT), STEM, "40"])
    source = json.loads((cache / f"{STEM}.json").read_text())
    backbone = small_resnet(1, num_classes=5)[:-1]
    backbone.load_state_dict(torch.load(cache / f"{STEM}.pt", weights_only=True))  # tensors
    return backbone, source["mean"], source["std"]


def extract(x, train_mode=False, sort_by=None):
    """The 64 numbers for x in grey, scaled as the source was, 500 images at a time."""
    backbone, mean, std = network()
    order = torch.arange(len(x)) if sort_by is None else sort_by.argsort(stable=True)
    x = (x[order].mean(1, keepdim=True) - mean) / std
    backbone.train(train_mode)  # in training mode batch norm uses each batch's statistics
    with torch.no_grad():
        z = torch.cat([backbone(part) for part in x.split(500)])
    return z[order.argsort()]


@functools.cache
def eval_features():
    return extract(labelled_x), extract(test_x)


def transfer(n, seed):
    """One network for every seed: the spread comes from the labelled subsets alone."""
    return eval_features()


def score(train_mode=False, by_class=False):
    """The probe at 1,000 labels, seed 0, with both sets of features extracted alike."""
    x, y = labels(1_000, 0)
    train = extract(x, train_mode, y if by_class else None)
    test = extract(test_x, train_mode, test_y if by_class else None)
    return linear_probe(train, y, test, test_y)


if __name__ == "__main__":
    print(HEADER)
    show("transfer, chapter 21", curve(transfer))
    print(f"1,000 labels, eval mode:                    {score():.3f}")
    print(f"training mode, batches as stored:           {score(train_mode=True):.3f}")
    print(f"training mode, batches sorted by class:     {score(True, by_class=True):.3f}")
    print(f"eval mode again, after the passes in train: {score():.3f}")
