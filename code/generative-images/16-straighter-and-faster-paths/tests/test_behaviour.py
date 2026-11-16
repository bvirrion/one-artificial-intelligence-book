"""The chapter's pieces without training: the crossing count, the bend of a path, one Euler
step of the exact field, the consistency function's boundary, the straight earlier point."""
import sys
from pathlib import Path

import torch
from lab.flowmatch import ode_sample, straightness
from lab.toy2d import velocity_oracle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_one_step import RING  # noqa: E402
from s02_crossing import bend, crossings  # noqa: E402
from s08_cd import jump  # noqa: E402
from s09_ct import on_path  # noqa: E402


def test_crossings_counts_an_x_and_not_parallels():
    a = torch.tensor([[0.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
    b = torch.tensor([[1.0, 1.0], [1.0, 0.0], [6.0, 5.0]])
    assert crossings(a, b) == 1 / 3


def test_bend_of_a_straight_and_a_right_angled_path():
    line = [torch.tensor([[float(i), 0.0]]) for i in range(5)]
    assert abs(bend(line)) < 1e-6
    corner = [torch.tensor([[0.0, 0.0]]), torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 1.0]])]
    assert abs(bend(corner) - (2 / 2 ** 0.5 - 1)) < 1e-6


def test_one_euler_step_of_the_exact_field_lands_on_the_mean():
    noise = torch.randn(500, 2, generator=torch.Generator().manual_seed(0))
    x = ode_sample(velocity_oracle(RING), None, None, 1, x_init=noise)
    assert float(x.abs().max()) < 1e-5


def test_straightness_of_a_constant_field_is_zero():
    noise = torch.randn(100, 2, generator=torch.Generator().manual_seed(1))
    s = straightness(lambda x, t, cond=None: torch.ones_like(x), noise, steps=10)
    assert float(s.max()) < 1e-10


def test_jump_is_the_identity_at_the_data_end():
    model = torch.nn.Linear(2, 2)
    x = torch.randn(50, 2, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        assert torch.equal(jump(lambda x, t: model(x), x, torch.zeros(50)), x)


def test_on_path_is_the_straight_conditional_point():
    x0, noise = torch.zeros(4, 2), torch.ones(4, 2)
    s = torch.tensor([0.0, 0.25, 0.5, 1.0])
    out = on_path(x0, noise, None, None, s)
    assert torch.allclose(out[:, 0], s)
