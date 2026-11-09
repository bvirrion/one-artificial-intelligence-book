"""lab.gpt: layout, causality, and the broken versions a test must catch."""
import pytest
import torch
from lab.checks import assert_causal
from lab.gpt import GPT, CausalSelfAttention, GPTConfig
from lab.trainer import evaluate, sample, train
from torch import nn

CFG = GPTConfig(50, 32, 2, 2, 16)


def model(cfg=CFG, seed=0):
    torch.manual_seed(seed)
    return GPT(cfg)


def test_base_size_and_layout():
    m = GPT(GPTConfig(528, 128, 4, 4, 128))
    assert sum(p.numel() for p in m.parameters()) == 942_848
    names = set(m.state_dict())
    assert {"token.weight", "position.weight", "norm.weight", "norm.bias", "head.weight",
            "blocks.3.norm1.weight", "blocks.3.norm2.bias", "blocks.3.attention.query.weight",
            "blocks.3.attention.key.weight", "blocks.3.attention.value.weight", "blocks.3.attention.out.weight",
            "blocks.3.feed_forward.0.weight", "blocks.3.feed_forward.0.bias",
            "blocks.3.feed_forward.2.weight", "blocks.3.feed_forward.2.bias"} <= names
    assert "head.bias" not in names and "blocks.0.attention.query.bias" not in names
    assert not any("future" in n for n in names), "the mask is not a weight and stays out of the state_dict"


def test_details_other_books_rely_on():
    m = model()
    b = m.blocks[0]
    assert b.feed_forward[1].approximate == "none"
    assert isinstance(b.feed_forward[2], nn.Linear) and b.feed_forward[2].out_features == CFG.d
    assert isinstance(b.attention.out, nn.Linear)
    assert m.head.weight is not m.token.weight, "the head is not tied"


def test_default_init_and_override():
    m = model(GPTConfig(500, 64, 2, 2, 32))
    assert m.token.weight.std().item() == pytest.approx(0.02, rel=0.1)
    assert m.blocks[0].attention.query.weight.std().item() == pytest.approx(0.02, rel=0.2)
    assert m.blocks[0].feed_forward[0].bias.abs().max() == 0
    assert (m.norm.weight == 1).all()

    def wider(module):
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=1.0)

    m.apply(wider)
    assert m.token.weight.std().item() == pytest.approx(1.0, rel=0.1)


@pytest.mark.parametrize("d, h", [(48, 3), (96, 6), (64, 1), (64, 64)])
def test_any_head_count_that_divides_d(d, h):
    m = model(GPTConfig(20, d, h, 1, 8))
    assert m(torch.zeros((2, 8), dtype=torch.long)).shape == (2, 8, 20)
    assert_causal(m, 20, length=8)


def test_heads_must_divide_d():
    with pytest.raises(ValueError, match="does not divide"):
        GPTConfig(20, 64, 3, 1, 8)


def test_any_length_up_to_the_block():
    m = model()
    for T in (1, 7, 16):
        assert m(torch.zeros((1, T), dtype=torch.long)).shape == (1, T, 50)


def test_prefix_gives_the_same_outputs():
    m = model()
    x = torch.randint(50, (1, 16))
    assert torch.allclose(m(x)[:, :5], m(x[:, :5]), atol=1e-5)


def test_causal_at_full_block():
    assert_causal(model(), 50, length=16)


def test_a_removed_mask_is_caught():
    m = model()
    for block in m.blocks:
        block.attention.future.zero_()
    with pytest.raises(AssertionError):
        assert_causal(m, 50, length=16)


def test_a_mask_removed_in_one_block_only_is_caught():
    m = model()
    m.blocks[-1].attention.future.zero_()
    with pytest.raises(AssertionError):
        assert_causal(m, 50, length=16)


class NoTranspose(CausalSelfAttention):
    """Heads rejoined without the transpose: every shape passes and positions mix."""

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.split(self.query(x)), self.split(self.key(x)), self.split(self.value(x))
        scores = (q @ k.transpose(-2, -1) / self.head_d**0.5).masked_fill(self.future[:T, :T], float("-inf"))
        return self.out((scores.softmax(dim=-1) @ v).reshape(B, T, d))


def test_heads_rejoined_without_transpose_are_caught():
    m = model()
    for block in m.blocks:
        block.attention = NoTranspose(CFG)
    with pytest.raises(AssertionError):
        assert_causal(m, 50, length=16)


def test_heads_see_their_own_slice():
    """Attention with h heads differs from one head at the same width: the split really happens."""
    torch.manual_seed(0)
    two = CausalSelfAttention(GPTConfig(10, 8, 2, 1, 4))
    one = CausalSelfAttention(GPTConfig(10, 8, 1, 1, 4))
    one.load_state_dict(two.state_dict())
    x = torch.randn(1, 4, 8)
    assert not torch.allclose(two(x), one(x))


def test_replaceable_head_and_features():
    m = model()
    x = torch.randint(50, (3, 16))
    assert m.features(x).shape == (3, 16, CFG.d)
    assert torch.equal(m.head(m.features(x)), m(x))
    m.head = nn.Linear(CFG.d, 1)
    assert m(x).shape == (3, 16, 1)


def test_a_raised_block_size_runs_untrained():
    m = model(GPTConfig(50, 32, 2, 1, 512))
    assert m(torch.zeros((1, 512), dtype=torch.long)).shape == (1, 512, 50)


def test_the_frozen_trainer_works_on_it():
    m = model(GPTConfig(20, 16, 2, 1, 8))
    tokens = torch.arange(600) % 20
    train(m, tokens, steps=60, batch_size=8, block_size=8, log_every=0)
    every, last = evaluate(m, tokens[540:], 8, n=8)
    assert every < 2.0 and last < 2.0


def test_the_frozen_sampler_works_on_it():
    class Tok:
        def encode(self, _):
            return [1, 2, 3]

        def decode(self, ids):
            return ids

    assert len(sample(model(), Tok(), "x", n=5, block_size=16)) == 8
