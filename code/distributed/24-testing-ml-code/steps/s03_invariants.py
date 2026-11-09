"""A new file: tests of what must hold whatever the weights, from lab.checks and lab.invariants, plus a
differential test of attention against PyTorch's own; the same ten mutants."""
import torch
import torch.nn.functional as F
from kit import CFG, TOKENS, grade, show
from lab.checks import assert_causal
from lab.invariants import assert_first_loss, assert_overfits_batch, assert_shifted
from s01_shape import test_shape


def model(module, seed=0):
    torch.manual_seed(seed)
    return module.GPT(CFG)


def test_first_loss(module, train):
    assert_first_loss(model(module), CFG.vocab_size)


def test_causal(module, train):
    assert_causal(model(module), CFG.vocab_size, length=CFG.block_size)


def test_overfits_batch(module, train):
    x = TOKENS[:4 * 16].reshape(4, 16)
    assert_overfits_batch(model(module), x, TOKENS[1:4 * 16 + 1].reshape(4, 16), steps=200)


def test_shifted(module, train):
    assert_shifted(lambda m, tokens: train(m, tokens, steps=150, lr=1e-2))


def test_attention_matches_reference(module, train):
    attention = model(module).blocks[0].attention
    x = torch.randn(2, CFG.block_size, CFG.d, generator=torch.Generator().manual_seed(0))
    q, k, v = (attention.split(lin(x)) for lin in (attention.query, attention.key, attention.value))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(x.shape)
    assert torch.allclose(attention(x), attention.out(ref), atol=1e-5)


SUITE = [test_shape, test_first_loss, test_causal, test_overfits_batch, test_shifted, test_attention_matches_reference]

if __name__ == "__main__":
    show(grade(SUITE))
