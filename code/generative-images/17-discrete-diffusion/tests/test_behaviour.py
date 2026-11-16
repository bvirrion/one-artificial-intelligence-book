"""The chapter's pieces without training: the matrices and their closed forms, the uniform
reverse step, the bidirectional network, the exact two-name denoiser."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.gpt import GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_matrix import absorbing, leaky, uniform  # noqa: E402
from s02_closed_form import absorbing_bar, kept, uniform_bar  # noqa: E402
from s03_digits import bidirectional  # noqa: E402
from s05_uniform import BAR, STEP, K, T, reverse  # noqa: E402
from s10_parallel import exact  # noqa: E402


def test_rows_sum_to_one_except_the_leaky_matrix():
    for q in (uniform(0.1), absorbing(0.1), uniform_bar(torch.tensor(0.3)), absorbing_bar(0.3)):
        assert torch.allclose(q.sum(1), torch.ones(len(q), dtype=torch.float64))
    assert torch.allclose(leaky(0.1).sum(1), torch.full((18,), 0.9, dtype=torch.float64))


def test_linear_schedule_and_step_matrices():
    a = kept([1 / (40 - s) for s in range(40)])
    assert torch.allclose(a, 1 - torch.arange(1, 41, dtype=torch.float64) / 40)
    for t in range(1, T + 1):  # one step after the product to t - 1 gives the product to t
        assert torch.allclose(BAR[t - 1] @ STEP[t], BAR[t], atol=1e-6)


def test_uniform_reverse_step_is_a_distribution_and_exact_for_a_perfect_model():
    g = torch.Generator().manual_seed(0)
    x0, xt = torch.randint(K, (4, 64), generator=g), torch.randint(K, (4, 64), generator=g)
    t = torch.tensor([1, 2, 8, 16])
    q = reverse(None, xt, t, x0)
    assert torch.allclose(q.sum(-1), torch.ones(4, 64), atol=1e-5)

    def perfect(ids):  # knows x0: logits 50 on it, after the time token's position
        return F.pad(F.one_hot(torch.cat([x0[:, :1], x0], 1), K).float() * 50, (0, T))
    assert torch.allclose(reverse(perfect, xt, t), q, atol=1e-4)


def test_cleared_mask_makes_the_network_see_the_future():
    model = bidirectional(GPTConfig(18, 16, 2, 1, 8))
    a = torch.zeros(1, 8, dtype=torch.long)
    b = a.clone()
    b[0, 7] = 5
    with torch.no_grad():
        assert not torch.allclose(model(a)[0, 0], model(b)[0, 0])


def test_exact_denoiser():
    z = torch.tensor([[4, 4], [0, 4], [4, 3]])
    p = exact(z).exp()
    assert torch.allclose(p.sum(-1), torch.ones(3, 2, dtype=torch.float64))
    assert abs(float(p[0, 0, 0]) - 0.5) < 1e-12 and float(p[1, 1, 1]) > 0.999
    assert float(p[2, 0, 2]) > 0.999
