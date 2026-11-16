"""The chapter's pieces on small inputs: the 1D formula, couplings, flows, dequantisation."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_1d import MAPS, cubic_inverse, pushed_density  # noqa: E402
from s02_2d_jacobian import linear_log_density  # noqa: E402
from s03_general_cost import logdet_by_autograd, residual  # noqa: E402
from s04_coupling import AffineCoupling  # noqa: E402
from s05_invert import check_layer  # noqa: E402
from s06_stack import Flow, fit  # noqa: E402
from s09_dequant import bits_per_dim  # noqa: E402
from s10_images import ImageFlow  # noqa: E402


def test_pushed_densities_integrate_to_one_and_cubic_inverse_inverts():
    for (_, inverse, derivative, _), edge in zip(MAPS.values(), (0.99999, 60.0), strict=True):
        y = torch.linspace(-edge, edge, 200001, dtype=torch.float64)
        mass = torch.trapezoid(pushed_density(y, inverse, derivative), y)
        assert 0.999 < mass < 1.001
    y = torch.tensor([-5.0, 0.0, 2.0, 30.0], dtype=torch.float64)
    x = cubic_inverse(y)
    assert torch.allclose(x**3 + x, y, atol=1e-9)


def test_linear_density_matches_the_gaussian_formula():
    a = torch.tensor([[2.0, 1.0], [0.0, 1.5]], dtype=torch.float64)
    assert math.isclose(linear_log_density(torch.zeros(1, 2, dtype=torch.float64), a).exp().item(),
                        1 / (2 * math.pi * 3), rel_tol=1e-12)


def test_general_logdet_of_a_linear_map_is_its_logdet():
    net = torch.nn.Linear(5, 5, bias=False).double()
    x = torch.randn(3, 5, dtype=torch.float64)
    expected = torch.linalg.slogdet(torch.eye(5, dtype=torch.float64) + net.weight).logabsdet
    assert torch.allclose(logdet_by_autograd(residual(net), x), expected.expand(3))


def test_coupling_inverts_and_its_logdet_is_exact_with_and_without_a_bound():
    torch.manual_seed(0)
    x = torch.randn(16, 4, dtype=torch.float64)
    for bound in (None, 2.0):
        layer = AffineCoupling(torch.tensor([0, 1, 1, 0]), hidden=8, bound=bound).double()
        inv, ld = check_layer(layer, x)
        assert inv < 1e-12 and ld < 1e-12


def test_bounded_log_scale_stays_in_bounds():
    layer = AffineCoupling(torch.tensor([1, 0]), hidden=8, bound=2.0)
    for p in layer.parameters():
        torch.nn.init.constant_(p, 50.0)
    log_scale, _ = layer.scale_shift(torch.ones(3, 2))
    assert log_scale.abs().max() <= 2.0


def test_flow_density_integrates_to_one_and_samples_invert():
    flow = Flow(layers=4, hidden=16)
    axis = torch.linspace(-8, 8, 321)
    grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).reshape(-1, 2)
    with torch.no_grad():
        mass = flow.log_prob(grid).exp().sum() * (axis[1] - axis[0]) ** 2
        z = flow.sample(50, torch.Generator().manual_seed(0))
        back, _ = flow.to_base(z)
    assert 0.97 < mass < 1.03
    assert back.abs().max() < 10


def test_fit_raises_the_likelihood():
    x = torch.randn(256, 2) * torch.tensor([2.0, 0.5])
    flow = Flow(layers=2, hidden=16)
    before = flow.log_prob(x).mean().item()
    fit(flow, x, steps=100, lr=1e-2)
    assert flow.log_prob(x).mean().item() > before


def test_bits_per_dim_and_image_flow_shapes():
    assert math.isclose(bits_per_dim(64 * math.log(17)), 0.0, abs_tol=1e-12)
    assert math.isclose(bits_per_dim(0.0), math.log2(17))
    flow = ImageFlow(layers=2, width=4)
    x = torch.rand(3, 1, 8, 8)
    with torch.no_grad():
        assert flow.log_prob(x).shape == (3,)
        assert flow.sample(2, torch.Generator().manual_seed(0)).shape == (2, 1, 8, 8)
        layer = flow.layers[0]
        y, _ = layer(x)
        assert torch.allclose(layer.inverse(y), x, atol=1e-5)
