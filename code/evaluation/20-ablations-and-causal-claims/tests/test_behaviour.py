"""What ch. 20 relies on, with no long run: CI checks this. The recipes are the ones the
chapter names; the shifts move images without changing their size; a short run is
deterministic and its parts change it."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from ablate import BARE, PARTS, RECIPE, corners, recipe, shifted, train  # noqa: E402


def test_recipes():
    assert PARTS == ("augment", "dropout", "warmup", "smooth")
    assert all(RECIPE[p] == 1 for p in PARTS) and all(BARE[p] == 0 for p in PARTS)
    assert recipe(augment=0) == {**RECIPE, "augment": 0} and RECIPE["penalty"] == 0.0
    assert len(corners()) == 16 and corners()[0] == BARE and corners()[-1] == RECIPE


def test_shifts():
    x = torch.zeros(5, 1, 8, 8)
    x[:, 0, 3, 4] = 1.0
    out = shifted(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape and torch.allclose(out.sum((1, 2, 3)), torch.ones(5))


def test_short_runs():
    short = {**BARE, "epochs": 1}
    a = train(short, 0)
    assert len(a) == 300 and set(a) <= {"0", "1"} and a == train(short, 0)
    assert train({**short, "smooth": 1}, 0) != a and train({**short, "dropout": 1}, 0) != a
