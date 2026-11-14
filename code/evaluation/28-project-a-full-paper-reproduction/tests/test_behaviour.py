"""What ch. 28 relies on, with no training run: CI checks this. The split covers every
equation once, at the stated fraction, and marks mirrors correctly; first() reads the first
check at a level; the grid holds the runs the chapter reads; the criteria file still
matches the claims."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import criteria  # noqa: E402
from grokking import MAIN, first, grid, split  # noqa: E402


def test_split():
    p = 11
    x, y, train, mirror = split(p, 0.3, seed=0)
    assert x.shape == (p * p, 3) and (x[:, 2] == p).all()
    assert torch.equal(y, (x[:, 0] + x[:, 1]) % p)
    assert int(train.sum()) == round(0.3 * p * p)
    for i in range(p * p):
        a, b = x[i, 0].item(), x[i, 1].item()
        assert mirror[i].item() == train[b * p + a].item()
    _, _, again, _ = split(p, 0.3, seed=0)
    assert torch.equal(train, again)


def test_first():
    log = {"step": [0, 50, 100], "test": [0.1, 0.995, 0.98]}
    assert first(log, "test") == 50 and first(log, "test", 0.999) is None


def test_grid():
    runs = list(grid())
    assert len(runs) == 30 and {"seed": 0} in runs and {"d": 128} in runs
    assert MAIN["p"] == 97 and MAIN["fraction"] == 0.3 and MAIN["decay"] == 1.0


def test_criteria_fixed():
    fixed = (HERE / "criteria.sha256").read_text().strip()
    assert criteria.fingerprint() == fixed
