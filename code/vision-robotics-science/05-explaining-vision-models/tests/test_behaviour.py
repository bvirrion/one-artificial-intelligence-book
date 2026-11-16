"""The attribution methods on untrained networks and generated images (no download): completeness
of integrated gradients, the linear cases where each method has a known answer, the cascade's
layer order, Grad-CAM's shape and sign, and the planted mark."""
import sys
from pathlib import Path

import torch
from lab import nets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import explain as E  # noqa: E402


def setup(seed=0):
    torch.manual_seed(seed)
    return nets.small_cnn(1, 10, width=32).eval(), torch.rand(4, 1, 28, 28), torch.tensor([0, 3, 5, 9])


def test_integrated_gradients_are_complete():
    model, x, c = setup()
    ig = E.integrated(model, x, c, steps=50).sum((1, 2, 3))
    with torch.no_grad():
        change = (model(x) - model(torch.zeros_like(x))).gather(1, c[:, None])[:, 0]
    assert torch.allclose(ig, change, rtol=0.02, atol=1e-3)


def test_linear_model_answers():
    """For a linear logit w.x, the gradient is w, gradient x input and integrated gradients from
    black are both w * x, and SmoothGrad is w whatever the noise."""
    lin = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(784, 2))
    x, c = torch.rand(3, 1, 28, 28), torch.tensor([1, 1, 0])
    w = lin[1].weight.detach()[c].view_as(x)
    assert torch.allclose(E.gradient(lin, x, c), w)
    assert torch.allclose(E.grad_input(lin, x, c), w * x)
    assert torch.allclose(E.integrated(lin, x, c, steps=7), w * x, atol=1e-6)
    assert torch.allclose(E.smoothgrad(lin, x, c, n=3), w, atol=1e-6)


def test_occlusion_of_a_linear_model_spreads_w_times_x():
    """Blacking out a patch drops a linear logit by the sum of w * x over it; spread back over
    the patch and averaged over the patches covering a pixel, an all-ones w gives a smooth map."""
    lin = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(784, 1, bias=False))
    torch.nn.init.ones_(lin[1].weight)
    x = torch.zeros(1, 1, 28, 28)
    x[..., 10:14, 10:14] = 1.0
    m = E.occlusion(lin, x, torch.tensor([0]))
    assert m[0, 0, 0, 0] == 0 and m[0, 0, 12, 12] > 0
    assert m[0, 0, 11, 11] >= m[0, 0, 6, 6]


def test_randomised_goes_from_the_top():
    model, _, _ = setup()
    once = E.randomised(model, 1)
    assert not torch.equal(once[7].weight, model[7].weight)
    assert torch.equal(once[3].weight, model[3].weight)
    assert torch.equal(once[0].weight, model[0].weight)
    full = E.randomised(model, 3)
    assert not torch.equal(full[0].weight, model[0].weight)


def test_gradcam_is_non_negative_and_full_size():
    model, x, c = setup()
    cam = E.gradcam(model, x, c)
    assert cam.shape == x.shape and (cam >= 0).all()


def test_rank_and_mark():
    a = torch.rand(2, 1, 28, 28)
    assert torch.allclose(torch.tensor(E.rank(a, a)), torch.ones(2, dtype=torch.float64))
    assert torch.allclose(torch.tensor(E.rank(a, -a)), torch.ones(2, dtype=torch.float64))
    z = E.mark(torch.zeros(1, 1, 28, 28))
    assert z.sum() == 2 and z[0, 0, 0, 0] == 1 and z[0, 0, 0, 1] == 1
