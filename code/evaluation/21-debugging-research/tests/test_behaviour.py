"""What ch. 21 relies on, with no long run: CI checks this. Each switch plants its bug in the
data or the metric and nowhere else; the checks that need no training see the bugs they are
written for and pass the clean pipeline; a short run is deterministic."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from checklist import CHECKS, COST, metric, overlap  # noqa: E402
from trial import BUGS, CLEAN, data, honest, pipeline, score, shifted  # noqa: E402


def test_switches():
    assert set(BUGS) == {"leak", "feature", "path", "top2", "lucky", "fit_all"}
    assert pipeline() == {"augment": 1} and pipeline("leak") == {"augment": 1, "leak": 1}
    assert honest({"lucky": 1}) == CLEAN and list(CHECKS) == list(COST)


def test_data():
    (x, y), (xe, ye) = data(CLEAN, 0)
    assert x.shape == (1100, 64) and xe.shape == (300, 64)
    (x, _), _ = data({**CLEAN, "augment": 1}, 0)
    assert x.shape == (2200, 64)
    (x, _), _ = data({**CLEAN, "augment": 1, "leak": 1}, 0)
    assert x.shape == (2800, 64)
    (x, y), (xe, ye) = data({**CLEAN, "feature": 1}, 0)
    assert torch.equal(x[:, 64], 1.0 * y) and torch.equal(xe[:, 64], 1.0 * ye)
    (_, _), (xe, _) = data({**CLEAN, "path": 1}, 0)
    (x, _), _ = data(CLEAN, 0)
    assert torch.equal(xe, x[:300])


def test_shift_and_metric():
    img = torch.zeros(4, 1, 8, 8)
    img[:, 0, 4, 4] = 1.0
    assert torch.allclose(shifted(img, torch.Generator().manual_seed(0)).sum((1, 2, 3)),
                          torch.ones(4))
    logits = torch.tensor([[0.0, 2.0, 1.0]])
    assert not score(logits, torch.tensor([2]), CLEAN).any()
    assert score(logits, torch.tensor([2]), {**CLEAN, "top2": 1}).all()


def test_free_checks():
    assert not overlap({}) and not metric({})
    assert overlap(pipeline("leak")) and overlap(pipeline("path"))
    assert overlap(pipeline("fit_all")) and metric(pipeline("top2"))
    assert not overlap(pipeline()) and not metric(pipeline("leak"))
