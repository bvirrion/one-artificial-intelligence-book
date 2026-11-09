import torch
from lab.gpt import Block, GPTConfig
from torch.utils.checkpoint import checkpoint

cfg = GPTConfig(vocab_size=512, d=64, heads=2, layers=1, block_size=64)
torch.manual_seed(1)
block = torch.nn.Sequential(Block(cfg), torch.nn.Dropout(0.1))  # dropout inside the checkpointed part
x = torch.randn(8, 64, 64, generator=torch.Generator().manual_seed(2))


def gradients(forward):
    block.zero_grad()
    torch.manual_seed(3)  # the forward pass draws the same mask whichever way it runs
    forward(x).square().mean().backward()
    return torch.cat([p.grad.reshape(-1) for p in block.parameters()])


plain = gradients(block)
for preserve in (True, False):
    ck = gradients(lambda x, preserve=preserve: checkpoint(block, x, use_reentrant=False,
                                                           preserve_rng_state=preserve))
    print(f"preserve_rng_state={preserve!s:5}: largest gradient difference from the plain block "
          f"{(ck - plain).abs().max():.1e}, of a largest gradient {plain.abs().max():.1e}")
