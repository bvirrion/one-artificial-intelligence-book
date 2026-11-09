"""The chapter's layers, augmentations and losses on small inputs, each with a mutant that the test catches."""
import copy
import math

import pytest
import torch
from lab.images import make_shapes
from torch import nn
from torch.nn import functional as F


class Dropout(nn.Module):
    def __init__(self, p=0.5, rescale=True, respect_mode=True):
        super().__init__()
        self.p, self.rescale, self.respect_mode = p, rescale, respect_mode

    def forward(self, h):
        if (self.respect_mode and not self.training) or self.p == 0:
            return h
        keep = torch.empty_like(h).bernoulli_(1 - self.p)
        return h * keep / (1 - self.p) if self.rescale else h * keep


def shift(images, most=2, roll=False):
    n, _, h, w = images.shape
    dy, dx = torch.randint(0, 2 * most + 1, (2, n))
    if roll:
        return torch.stack([torch.roll(images[i], (int(dy[i]) - most, int(dx[i]) - most), (1, 2)) for i in range(n)])
    padded = F.pad(images, (most, most, most, most))
    return torch.stack([padded[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(n)])


def test_dropout_matches_torch_and_keeps_the_mean_and_a_mutant_without_rescale_does_not():
    h = torch.ones(8, 20_000)
    for p in (0.2, 0.5):
        torch.manual_seed(3)
        ours = Dropout(p)(h)
        torch.manual_seed(3)
        assert torch.equal(ours, nn.Dropout(p)(h))
        assert ours.mean().item() == pytest.approx(1, abs=0.02)
        assert ours.var().item() == pytest.approx(p / (1 - p), rel=0.05)
    torch.manual_seed(3)
    assert Dropout(0.5, rescale=False)(h).mean().item() == pytest.approx(0.5, abs=0.02)


def test_evaluation_is_deterministic_only_in_eval_mode():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), Dropout(0.5), nn.Linear(64, 3))
    x = torch.randn(50, 20)
    model.eval()
    assert torch.equal(model(x), model(x))
    model.train()
    assert not torch.equal(model(x), model(x))
    mutant = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), Dropout(0.5, respect_mode=False), nn.Linear(64, 3)).eval()
    assert not torch.equal(mutant(x), mutant(x))


def test_no_rescale_inflates_the_logits_at_evaluation():
    """Trained without the rescale, a layer sees inputs twice as large at evaluation as on average in training."""
    torch.manual_seed(0)
    h = torch.rand(1000, 64)
    layer = Dropout(0.5, rescale=False)
    trained_on = layer(h).mean().item()
    layer.eval()
    assert layer(h).mean().item() / trained_on == pytest.approx(2, rel=0.05)


def test_shift_moves_by_whole_pixels_and_fills_with_zeros_and_a_rolling_mutant_wraps():
    image = torch.zeros(1, 1, 8, 8)
    image[0, 0, 0, 0] = 1.0
    torch.manual_seed(0)
    moved = [shift(image) for _ in range(50)]
    assert all(m.sum().item() in (0.0, 1.0) for m in moved)
    assert any(m.sum().item() == 0.0 for m in moved)
    assert all(m[0, 0, 3:, 3:].sum().item() == 0 for m in moved)
    torch.manual_seed(0)
    rolled = [shift(image, roll=True) for _ in range(50)]
    assert all(m.sum().item() == 1.0 for m in rolled) and any(m[0, 0, 6:, :].sum().item() == 1 for m in rolled)


def test_shift_and_flip_on_generated_shapes_keep_the_ink():
    images, _ = make_shapes(16, seed=1)
    torch.manual_seed(0)
    ink = (images > 0.5).sum((1, 2, 3))
    assert torch.equal((images.flip(3) > 0.5).sum((1, 2, 3)), ink)
    moved = (shift(images) > 0.5).sum((1, 2, 3))
    assert (moved <= ink).all() and (moved >= ink * 0.8).all()
    column = torch.arange(16.0)
    centre = ((images[:, 0] > 0.5).float() * column).sum((1, 2)) / ink
    mirrored = ((images.flip(3)[:, 0] > 0.5).float() * column).sum((1, 2)) / ink
    assert torch.allclose(centre + mirrored, torch.full_like(centre, 15.0))


def test_label_smoothing_matches_its_formula_and_its_floor_and_a_mutant_target_does_not():
    torch.manual_seed(0)
    labels, eps, k = torch.randint(0, 10, (32,)), 0.1, 10
    logits = torch.randn(32, 10) + 4 * F.one_hot(labels, 10)
    target = torch.full((32, k), eps / k).scatter_add(1, labels[:, None], torch.full((32, 1), 1 - eps))
    by_hand = -(target * logits.log_softmax(1)).sum(1).mean()
    assert F.cross_entropy(logits, labels, label_smoothing=eps).item() == pytest.approx(by_hand.item(), abs=1e-6)
    mutant = torch.full((32, k), eps / (k - 1)).scatter(1, labels[:, None], 1 - eps)
    assert abs(-(mutant * logits.log_softmax(1)).sum(1).mean().item() - by_hand.item()) > 1e-3
    best = torch.zeros(1, k)
    best[0, 3] = math.log(0.91 / 0.01)
    floor = -(0.91 * math.log(0.91) + 9 * 0.01 * math.log(0.01))
    assert F.cross_entropy(best, torch.tensor([3]), label_smoothing=eps).item() == pytest.approx(floor, abs=1e-6)
    for gap in (3.5, 5.5):
        best[0, 3] = gap
        assert F.cross_entropy(best, torch.tensor([3]), label_smoothing=eps).item() > floor + 1e-3


def test_mixup_loss_is_the_cross_entropy_against_the_mixed_target():
    torch.manual_seed(0)
    out, a, b, share = torch.randn(16, 10), torch.randint(0, 10, (16,)), torch.randint(0, 10, (16,)), 0.3
    mixed = share * F.one_hot(a, 10) + (1 - share) * F.one_hot(b, 10)
    ours = share * F.cross_entropy(out, a) + (1 - share) * F.cross_entropy(out, b)
    assert ours.item() == pytest.approx(F.cross_entropy(out, mixed.float()).item(), abs=1e-6)


def test_saved_best_weights_need_a_copy_and_a_mutant_without_one_tracks_the_current_weights():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    copied, referenced = copy.deepcopy(model.state_dict()), model.state_dict()
    before = model.weight.detach().clone()
    for _ in range(3):
        loss = model(torch.randn(8, 4)).pow(2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.equal(copied["weight"], before)
    assert torch.equal(referenced["weight"], model.weight) and not torch.equal(referenced["weight"], before)


def test_gradient_descent_on_a_quadratic_matches_the_closed_form_and_the_penalty_matches_its_own():
    curvatures, target, eta, steps = torch.tensor([0.5, 2.0, 8.0], dtype=torch.float64), torch.ones(3, dtype=torch.float64), 0.05, 40
    w = torch.zeros(3, dtype=torch.float64)
    for _ in range(steps):
        w = w - eta * curvatures * (w - target)
    assert torch.allclose(w, (1 - (1 - eta * curvatures) ** steps) * target)
    nu = 1 / (eta * steps)
    penalised = torch.linalg.solve(torch.diag(curvatures) + nu * torch.eye(3, dtype=torch.float64), curvatures * target)
    assert torch.allclose(penalised, curvatures / (curvatures + nu))
    assert (w - penalised).abs().max().item() < 0.25


def test_calibration_error_is_zero_when_confidence_equals_accuracy_and_positive_when_overconfident():
    def ece(confidence, right, bins=10):
        which = (confidence * bins).ceil().clamp(1, bins)
        return sum(((which == b).float().mean() * (right[which == b].mean() - confidence[which == b].mean()).abs()).item()
                   for b in range(1, bins + 1) if (which == b).any())

    torch.manual_seed(0)
    confidence = torch.full((100_000,), 0.75)
    right = (torch.rand(100_000) < 0.75).float()
    assert ece(confidence, right) < 0.01
    assert ece(torch.full((100_000,), 0.95), right) == pytest.approx(0.20, abs=0.01)
