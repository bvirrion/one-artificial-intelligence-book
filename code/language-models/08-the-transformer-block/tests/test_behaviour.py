"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version."""
import pytest
import torch
import torch.nn.functional as F
from lab.checks import assert_causal
from lab.gpt import GPT, Block, GPTConfig

CFG = GPTConfig(vocab_size=64, d=32, heads=4, layers=2, block_size=16)


def joined_without_transpose(attention, x):
    B, T, d = x.shape
    q, k, v = attention.split(attention.query(x)), attention.split(attention.key(x)), attention.split(attention.value(x))
    scores = (q @ k.transpose(-2, -1) / attention.head_d**0.5).masked_fill(attention.future[:T, :T], float("-inf"))
    return attention.out((scores.softmax(dim=-1) @ v).reshape(B, T, d))


def norm_over_positions(block, x):
    def time_norm(y):
        return F.layer_norm(y.transpose(1, 2), (y.shape[1],)).transpose(1, 2)

    x = x + block.attention(time_norm(x))
    return x + block.feed_forward(time_norm(x))


def test_the_lab_model_is_causal():
    torch.manual_seed(0)
    assert_causal(GPT(CFG), 64)


@pytest.mark.parametrize("bug", ["transpose", "norm"])
def test_both_silent_bugs_fail_the_causality_test(bug):
    torch.manual_seed(0)
    model = GPT(CFG)
    for block in model.blocks:
        if bug == "transpose":
            block.attention.forward = joined_without_transpose.__get__(block.attention)
        else:
            block.forward = norm_over_positions.__get__(block)
    with pytest.raises(AssertionError):
        assert_causal(model, 64)


def test_heads_must_divide_d():
    with pytest.raises(ValueError):
        GPTConfig(vocab_size=64, d=64, heads=3, layers=1, block_size=16)


@pytest.mark.parametrize("d,m", [(32, 4), (64, 4), (64, 2)])
def test_block_parameter_count(d, m):
    cfg = GPTConfig(vocab_size=64, d=d, heads=2, layers=1, block_size=16, ff_mult=m)
    expected = 4 * d * d + 2 * m * d * d + m * d + d + 4 * d
    assert sum(p.numel() for p in Block(cfg).parameters()) == expected
    assert expected == 12 * d * d + 9 * d or m != 4


def test_heads_do_not_change_the_count():
    counts = {sum(p.numel() for p in GPT(GPTConfig(64, 32, h, 1, 16)).parameters()) for h in (1, 2, 4, 8)}
    assert len(counts) == 1


def test_a_block_with_silent_branches_is_the_identity():
    torch.manual_seed(0)
    block = Block(CFG)
    torch.nn.init.zeros_(block.attention.out.weight)
    torch.nn.init.zeros_(block.feed_forward[2].weight)
    torch.nn.init.zeros_(block.feed_forward[2].bias)
    x = torch.randn(2, 16, 32)
    assert torch.equal(block(x), x)


def last_ff_grad(layers):
    torch.manual_seed(0)
    model = GPT(GPTConfig(64, 32, 2, layers, 16))
    g = torch.Generator().manual_seed(0)
    x, y = torch.randint(64, (8, 16), generator=g), torch.randint(64, (8, 16), generator=g)
    F.cross_entropy(model(x).reshape(-1, 64), y.reshape(-1)).backward()
    return model.blocks[-1].feed_forward[2].weight.grad.norm().item()


def test_pre_norm_last_block_gradient_shrinks_with_depth():
    assert last_ff_grad(16) < 0.7 * last_ff_grad(2)
