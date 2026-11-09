"""Exercise 8: with half the labels redrawn, which training labels are fitted first."""
import json
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.runcache import atomic_json, cache_dir, fingerprint  # noqa: E402
from s01_fit import corrupt, mlp, x, y  # noqa: E402

STEPS = Path(__file__).resolve().parents[1] / "steps"


def record():
    """The fit of s01, epoch by epoch: which training labels the network gets right."""
    path = cache_dir() / f"dl27-exercise-{fingerprint(Path(__file__), STEPS / 's01_fit.py')}.json"
    if not path.exists():
        model, labels = mlp(), corrupt(y, 0.5)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
        g, right = torch.Generator().manual_seed(0), []
        while not right or not all(right[-1]):
            model.train()
            for idx in torch.randperm(len(x), generator=g).split(100):
                loss = nn.functional.cross_entropy(model(x[idx]), labels[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                right.append((model(x).argmax(1) == labels).tolist())
        atomic_json(right, path)
    return torch.tensor(json.loads(path.read_text()))


if __name__ == "__main__":
    right, changed = record(), corrupt(y, 0.5) != y
    print(f"{len(right)} epochs; {int(changed.sum())} labels changed, {int((~changed).sum())} not")
    print("epoch   unchanged labels fitted   changed labels fitted")
    for epoch in (1, 5, 10, 20, 40, 80, len(right)):
        row = right[epoch - 1]
        print(f"{epoch:5d}{row[~changed].float().mean():21.3f}{row[changed].float().mean():24.3f}")
