"""What the chapter claims about its settings, its audit and the two DP-SGD variants, checked fast
(CI): no model is trained or loaded; the audit runs on made-up scores and dp_step on a tiny
linear model."""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab import dp
from lab import privacy_attacks as pa

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from project import BATCH, SECRETS, SIGMAS, epsilon  # noqa: E402
from s06_audit import audit  # noqa: E402


def test_the_training_set_and_its_secrets():
    texts = pa.training_texts("first", SECRETS)
    assert len(texts) == 1170 and len(set(texts)) == 1020
    assert [c for _, _, c in SECRETS] == [1] * 10 + [16] * 10
    assert len(pa.training_texts("first", SECRETS, dedup=True)) == 1020


def test_the_accountant_values_the_chapter_quotes():
    assert SIGMAS == (0.0, 0.5, 1.0, 2.0, 4.0, 8.0) and math.isinf(epsilon(0.0))
    assert [round(epsilon(s), 2) for s in SIGMAS[1:]] == [84.37, 11.41, 3.98, 1.75, 0.83]
    assert round(epsilon(4.0, dedup=True), 2) == 1.88 and round(epsilon(2.0, dedup=True), 2) == 4.29
    assert dp.records_steps(16, SECRETS, batch=BATCH) == 147
    assert round(dp.rdp_epsilon(1.0, 4.0, 1, 1e-5)[0], 2) == 1.23


def test_the_audit_on_made_up_scores():
    apart = audit(torch.arange(500.0) + 1000, torch.arange(500.0) % 250)
    assert round(apart[0], 2) == 4.21 and apart[1:] == (250, 0)
    g = torch.Generator().manual_seed(0)
    same = audit(torch.randn(1000, generator=g), torch.randn(1000, generator=g))
    assert same[0] <= 0.5


def step_change(where, with_odd):
    """How far one noiseless DP-SGD step moves a linear model, with and without a large example."""
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    x, y = torch.randn(16, 4) * 0.1, torch.zeros(16, 1)
    if with_odd:
        x, y = torch.cat([x, torch.full((1, 4), 30.0)]), torch.cat([y, torch.full((1, 1), 30.0)])
    before = model.weight.detach().clone()
    dp.dp_step(model, F.mse_loss, x, y, 1.0, 0.0, 1.0, torch.Generator(), 16, where)
    return model.weight.detach() - before


def test_clipping_each_example_bounds_one_examples_influence_and_the_mutant_does_not():
    honest = (step_change("example", True) - step_change("example", False)).norm()
    mutant = (step_change("batch", True) - step_change("batch", False)).norm()
    assert honest <= 1.0 / 16 + 1e-6
    assert mutant > 10 * honest
