"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version.

Grouped attention against multi-head attention with copied key and value weights, and against a mutant that assigns
the groups round-robin; the band mask against an off-by-one mutant and a mutant that forgets the future; the reach of
N windowed blocks; the copy task on either side of the reach. The cached runs are `reference`.
"""
import importlib.util
import statistics
import sys
from pathlib import Path

import pytest
import torch
from lab import checks
from lab.gpt import GPT, CausalSelfAttention, GPTConfig
from lab.modern import GroupedAttention, band_mask

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
CFG = GPTConfig(64, 32, 4, 2, 16)


class RoundRobin(GroupedAttention):
    def forward(self, x):
        B, T, d = x.shape
        q = self.query(x).view(B, T, self.heads, self.head_d).transpose(1, 2)
        k = self.key(x).view(B, T, self.groups, self.head_d).transpose(1, 2).repeat(1, self.heads // self.groups, 1, 1)
        v = self.value(x).view(B, T, self.groups, self.head_d).transpose(1, 2).repeat(1, self.heads // self.groups, 1, 1)
        scores = (q @ k.transpose(-2, -1) / self.head_d**0.5).masked_fill(self.blocked[:T, :T], float("-inf"))
        return self.out((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, T, d))


def equals_mha_with_copied_heads(attention_class, groups=2):
    """A grouped layer equals multi-head attention whose head i reads key-value head i // (h / g)."""
    torch.manual_seed(0)
    grouped = attention_class(CFG, groups)
    mha = CausalSelfAttention(CFG)
    per = CFG.heads // groups
    for name in ("query", "out"):
        getattr(mha, name).weight.data.copy_(getattr(grouped, name).weight.data)
    for name in ("key", "value"):
        w = getattr(grouped, name).weight.data.view(groups, CFG.head_d, CFG.d)
        getattr(mha, name).weight.data.copy_(w.repeat_interleave(per, dim=0).reshape(CFG.d, CFG.d))
    x = torch.randn(2, 9, CFG.d)
    return torch.allclose(grouped(x), mha(x), atol=1e-6)


@pytest.mark.parametrize("attention_class", [GroupedAttention, RoundRobin])
def test_groups_are_contiguous_blocks_of_heads(attention_class):
    assert equals_mha_with_copied_heads(attention_class) == (attention_class is GroupedAttention)


def test_as_many_groups_as_heads_is_the_lab_attention():
    assert equals_mha_with_copied_heads(GroupedAttention, groups=CFG.heads)


def test_groups_must_divide_heads():
    with pytest.raises(ValueError, match="8 heads do not split into 3 groups"):
        GroupedAttention(GPTConfig(64, 64, 8, 2, 16), 3)


def off_by_one(T, window=None):
    back = torch.arange(T)[:, None] - torch.arange(T)[None, :]
    return (back < 0) | (back > window) if window else back < 0


def forgets_the_future(T, window=None):
    back = torch.arange(T)[:, None] - torch.arange(T)[None, :]
    return back >= window if window else torch.zeros(T, T, dtype=torch.bool)


@pytest.mark.parametrize("mask", [band_mask, off_by_one])
def test_each_position_sees_itself_and_w_minus_1_before(mask):
    allowed = (~mask(10, 3)).sum(dim=1).tolist()
    assert (allowed == [1, 2] + [3] * 8) == (mask is band_mask)


def windowed(mask, layers=2, window=3, T=16):
    torch.manual_seed(0)
    model = GPT(GPTConfig(64, 32, 2, layers, T))
    for block in model.blocks:
        block.attention = GroupedAttention(model.cfg, 2, window)
        block.attention.blocked = mask(T, window)
    return model


@pytest.mark.parametrize("mask", [band_mask, forgets_the_future])
def test_windowed_attention_stays_causal(mask):
    try:
        checks.assert_causal(windowed(mask), 64, length=16)
        causal = True
    except AssertionError:
        causal = False
    assert causal == (mask is band_mask)


def reach(model, T=16):
    ids = torch.randint(64, (1, T), generator=torch.Generator().manual_seed(1))
    base = model(ids)[0, -1]
    moved = []
    for j in range(T):
        changed = ids.clone()
        changed[0, j] = (changed[0, j] + 1) % 64
        if (model(changed)[0, -1] - base).abs().max() > 0:
            moved.append(T - 1 - j)
    return max(moved)


@pytest.mark.parametrize("layers,window", [(1, 3), (2, 3), (2, 4), (3, 4)])
def test_n_blocks_of_window_w_reach_n_times_w_minus_1(layers, window):
    assert reach(windowed(band_mask, layers, window)) == layers * (window - 1)
    assert reach(windowed(off_by_one, layers, window)) == layers * window


def test_parameter_counts_and_cache_bytes():
    cfg = GPTConfig(528, 64, 8, 2, 64)
    counts = [sum(p.numel() for p in GroupedAttention(cfg, g).parameters()) for g in (1, 2, 4, 8)]
    assert counts == [9_216, 10_240, 12_288, 16_384]
    assert 2 * 4 * 4 * 32 * 4 == 4_096 and 2 * 32 * 8 * 128 * 2 * 8192 == 2**30


def test_the_copy_task_on_either_side_of_the_reach():
    from copy_task import accuracy
    assert accuracy(4, 7) > 0.9 and accuracy(4, 8) < 0.2 and accuracy(None, 8) > 0.9


@pytest.mark.reference
def test_the_cached_runs():
    spec = importlib.util.spec_from_file_location("attn16", HERE / "exercises" / "attn.py")
    attn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(attn)

    def mean(**changes):
        return statistics.mean(attn.run(seed, **changes)["val"] for seed in (1, 2, 3))

    full, two, mqa = mean(groups=4), mean(groups=2), mean(groups=1)
    assert 0 < two - full < mqa - full < 0.05
    assert mean(groups=4, window=4) < full - 0.1  # the window that cannot copy past 6 has the lower prose loss
    assert abs(mean(groups=4, window=16) - full) < 0.02
