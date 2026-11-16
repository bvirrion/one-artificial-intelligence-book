"""lab.maskdiff against exact answers: data whose optimal denoiser is known in closed form."""
import math

import torch
from lab.maskdiff import mask_forward, maskdiff_loss, maskdiff_sample

MASK = 2


def twins(z):
    """Exact denoiser for sequences that are all 0 or all 1, each with probability 1/2: any
    revealed token gives the answer; with none revealed, both are equally likely."""
    seen = (z != MASK).any(dim=1)
    value = torch.where(seen, z.masked_fill(z == MASK, -1).max(dim=1).values, torch.zeros(len(z)).long())
    p1 = torch.where(seen, value.double(), torch.full((len(z),), 0.5, dtype=torch.float64))
    logits = torch.stack([torch.log1p(-p1), torch.log(p1), torch.zeros_like(p1)], dim=-1)
    return logits.clamp(min=-60.0)[:, None, :].expand(z.shape[0], z.shape[1], 3)


def data(n, L, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(2, (n, 1), generator=g).expand(n, L).clone()


def test_forward_masks_a_share_t():
    x = torch.zeros(4000, 50, dtype=torch.long)
    z, masked = mask_forward(x, torch.full((4000,), 0.3), MASK, torch.Generator().manual_seed(0))
    assert abs(float(masked.double().mean()) - 0.3) < 0.005
    assert torch.equal(z == MASK, masked)


def test_bound_is_tight_for_the_exact_denoiser():
    L = 4
    loss = maskdiff_loss(twins, data(200000, L, 1), MASK, torch.Generator().manual_seed(2), eps=0.0)
    assert abs(float(loss) - math.log(2) / L) < 0.003  # log p(x) = -log 2 for L tokens


def test_unweighted_loss_is_not_the_bound():
    L = 4
    loss = maskdiff_loss(twins, data(200000, L, 3), MASK, torch.Generator().manual_seed(4),
                         weighted=False, eps=0.0)
    # only rows with every token masked cost log 2; per masked token that is E[t^L] / E[t] log 2
    expected = math.log(2) * (1 / (L + 1)) / (1 / 2)
    assert abs(float(loss) - expected) < 0.01 and abs(expected - math.log(2) / L) > 0.05


def test_sampler_keeps_twins_together():
    for steps in (1, 4, 16):
        x = maskdiff_sample(twins, (2000, 4), MASK, steps, torch.Generator().manual_seed(5))
        assert int((x == MASK).sum()) == 0
        same = float((x == x[:, :1]).all(dim=1).double().mean())
        if steps == 1:
            assert abs(same - 1 / 8) < 0.03  # four independent halves agree with probability 1/8
        else:
            assert same > 0.5


def test_sampler_draws_with_the_given_generator_only():
    a = maskdiff_sample(twins, (50, 4), MASK, 4, torch.Generator().manual_seed(6))
    torch.manual_seed(123)
    b = maskdiff_sample(twins, (50, 4), MASK, 4, torch.Generator().manual_seed(6))
    assert torch.equal(a, b)
