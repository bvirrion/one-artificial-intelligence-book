"""What the chapter claims, and each check rejecting a broken version: corrupt never touches
the prompt, draws one rate per window and labels exactly the corrupted positions (mutants: a
prompt masked too, one rate for the whole batch); still_masked ends at zero and never rises,
for every number of passes (mutant: s05's off-by-one); mask-predict runs one pass per pass,
leaves still_masked(k) masks after pass k and never writes the mask (mutant: the mask's
probability left in); sample_ar runs one pass per token and writes no reserved id; score is
the mean cross-entropy of the continuation; repeats counts a loop as s07 says."""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from lab.gpt import GPT, GPTConfig

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
import nar  # noqa: E402
from nar import IGNORE, MASK, PROMPT, N, corrupt, mask_predict, repeats, sample_ar, score  # noqa: E402


def small(seed=1, causal=True):
    torch.manual_seed(seed)
    model = GPT(GPTConfig(528, 32, 2, 2, 64)).eval()
    if not causal:
        for block in model.blocks:
            block.attention.future.zero_()
    return model


class Counting(torch.nn.Module):
    """A model that counts its calls and the masks in each input."""

    def __init__(self, model):
        super().__init__()
        self.model, self.masks = model, []

    def forward(self, ids):
        self.masks.append(int((ids == MASK).sum(1).max()))
        return self.model(ids)


def corrupt_prompt_too(x, g, noise="mask", vocab=512):
    """Mutant: the prompt can be chosen as well."""
    B, T = x.shape
    t = 1 - torch.rand(B, 1, generator=g)
    chosen = torch.rand(B, T, generator=g) < t
    return torch.where(chosen, MASK, x), torch.where(chosen, x, IGNORE), t


def corrupt_one_rate(x, g, noise="mask", vocab=512):
    """Mutant: one rate for the whole batch."""
    B, T = x.shape
    t = (1 - torch.rand(1, 1, generator=g)).expand(B, 1)
    chosen = torch.rand(B, T, generator=g) < t
    chosen[:, :PROMPT] = False
    return torch.where(chosen, MASK, x), torch.where(chosen, x, IGNORE), t


def corruption_ok(fn):
    x = torch.randint(512, (256, PROMPT + N), generator=torch.Generator().manual_seed(3))
    inputs, labels, t = fn(x, torch.Generator().manual_seed(4))
    chosen = labels != IGNORE
    return (not bool(chosen[:, :PROMPT].any()) and bool((inputs[chosen] == MASK).all())
            and bool((inputs[~chosen] == x[~chosen]).all()) and bool((labels[chosen] == x[chosen]).all())
            and float(t.min()) > 0 and float(t.max()) <= 1 and float(t.std()) > 0.2)


def test_corrupt_and_its_mutants():
    assert corruption_ok(corrupt)
    assert not corruption_ok(corrupt_prompt_too)
    assert not corruption_ok(corrupt_one_rate)


def test_random_noise_writes_real_tokens_only():
    x = torch.randint(512, (64, PROMPT + N), generator=torch.Generator().manual_seed(3))
    inputs, labels, _ = corrupt(x, torch.Generator().manual_seed(4), noise="random")
    assert int(inputs.max()) < 512 and int((labels != IGNORE).sum()) > 0


def off_by_one(k, passes, schedule="linear", n=N):
    return int(n * (passes - k + 1) / passes)


@pytest.mark.parametrize("schedule", ["linear", "cosine"])
def test_schedules_end_at_zero_and_never_rise(schedule):
    for passes in range(1, 65):
        left = [nar.still_masked(k, passes, schedule) for k in range(1, passes + 1)]
        assert left[-1] == 0 and all(a >= b for a, b in zip(left, left[1:], strict=False))
        assert left[0] <= N
    assert off_by_one(8, 8) == 4
    assert nar.still_masked(1, 8, "cosine") > nar.still_masked(1, 8, "linear")


def test_mask_predict_passes_masks_and_the_off_by_one_mutant(monkeypatch):
    prompts = torch.randint(512, (4, PROMPT), generator=torch.Generator().manual_seed(2))
    for passes in (1, 3, 8):
        model = Counting(small(causal=False))
        out = mask_predict(model, prompts, passes)
        assert len(model.masks) == passes and out.shape == (4, N)
        assert model.masks == [N] + [nar.still_masked(k, passes) for k in range(1, passes)]
        assert int((out == MASK).sum()) == 0
    monkeypatch.setattr(nar, "still_masked", off_by_one)
    out = nar.mask_predict(small(causal=False), prompts, 8)
    assert int((out == MASK).sum()) == 4 * 4


class LovesTheMask(torch.nn.Module):
    """A model whose most likely token is always the mask."""

    def forward(self, ids):
        logits = torch.zeros(*ids.shape, 528)
        logits[..., MASK] = 10.0
        logits[..., 7] = 5.0
        return logits


@torch.no_grad()
def mask_predict_mask_allowed(model, prompts, passes, n=N):
    """Mutant: the mask's probability left in."""
    B = prompts.shape[0]
    ids = torch.cat([prompts, torch.full((B, n), MASK)], 1)
    for _ in range(passes):
        masked = ids[:, -n:] == MASK
        pick = model(ids)[:, -n:].argmax(-1)
        ids[:, -n:] = torch.where(masked, pick, ids[:, -n:])
    return ids[:, -n:]


def test_mask_predict_never_writes_the_mask():
    prompts = torch.zeros(2, PROMPT, dtype=torch.long)
    assert int((mask_predict(LovesTheMask(), prompts, 4) == MASK).sum()) == 0
    assert bool((mask_predict(LovesTheMask(), prompts, 4) == 7).all())
    assert int((mask_predict_mask_allowed(LovesTheMask(), prompts, 4) == MASK).sum()) == 2 * N


def test_sample_ar_one_pass_a_token_and_no_reserved_id():
    model = Counting(small())
    prompts = torch.randint(512, (3, PROMPT), generator=torch.Generator().manual_seed(2))
    out = sample_ar(model, prompts, g=torch.Generator().manual_seed(1))
    assert len(model.masks) == N and out.shape == (3, N) and int(out.max()) < 512
    greedy = sample_ar(small(), prompts, temperature=0.0)
    assert torch.equal(greedy, sample_ar(small(), prompts, temperature=0.0))


def test_score_is_the_mean_cross_entropy():
    model = small()
    prompts = torch.randint(512, (2, PROMPT), generator=torch.Generator().manual_seed(2))
    cont = torch.randint(512, (2, 8), generator=torch.Generator().manual_seed(3))
    ids = torch.cat([prompts, cont], 1)
    with torch.no_grad():
        logits = model(ids)[:, PROMPT - 1:-1]
    want = F.cross_entropy(logits.flatten(0, 1), cont.flatten(), reduction="none").view(2, 8).mean(1)
    assert torch.allclose(score(model, prompts, cont), want, atol=1e-5)


def test_repeats_counts_a_loop():
    loop = torch.tensor([[i % 3 for i in range(32)]])
    same, distinct = repeats(loop)
    assert same == 0 and math.isclose(distinct, 3 / 31)
    assert repeats(torch.full((1, 32), 5)) == (1.0, 1 / 31)
