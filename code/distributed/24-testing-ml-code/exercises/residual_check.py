"""Exercise 5: a test that catches "no residual around attention". With the last linear map of attention and of the
feed-forward set to zero, every block must pass its input through unchanged."""
import _path  # noqa: F401
import torch
from kit import CFG, MUTANTS, mutate
from lab import gpt


def test_blocks_are_residual(module):
    torch.manual_seed(0)
    block = module.GPT(CFG).blocks[0]
    with torch.no_grad():
        block.attention.out.weight.zero_()
        block.feed_forward[2].weight.zero_()
        block.feed_forward[2].bias.zero_()
        x = torch.randn(2, CFG.block_size, CFG.d)
        assert torch.equal(block(x), x), "a block with silent branches changes its input"


for name, module in [("original", gpt)] + [(m[0], mutate(m[1], m[2], m[3])) for m in MUTANTS if m[1] is gpt]:
    try:
        test_blocks_are_residual(module)
        print(f"{name:29s} passes")
    except AssertionError as error:
        print(f"{name:29s} fails: {error}")
