import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import split, windows


def forward_post(block, x):
    x = block.norm1(x + block.attention(x))
    return block.norm2(x + block.feed_forward(x))


def forward_no_residual(block, x):
    return block.feed_forward(block.norm2(block.attention(block.norm1(x))))


def grad_norms(kind, layers=8):
    """Gradient norm of each block's last feed-forward weight, at initialisation."""
    torch.manual_seed(0)
    model = GPT(GPTConfig(512, d=64, heads=2, layers=layers, block_size=32))
    if kind != "pre-norm":
        step = forward_post if kind == "post-norm" else forward_no_residual
        for block in model.blocks:
            block.forward = step.__get__(block)
    g = torch.Generator().manual_seed(0)
    starts = torch.randint(len(train_data) - 33, (32,), generator=g)
    x, y = windows(train_data, starts, 32)
    F.cross_entropy(model(x).reshape(-1, 512), y.reshape(-1)).backward()
    return [block.feed_forward[2].weight.grad.norm().item() for block in model.blocks]


tok, tokens = load_sample()
train_data, _ = split(tokens)
for kind in ("pre-norm", "post-norm", "no residual"):
    print(f"{kind:12}", " ".join(f"{g:.4f}" for g in grad_norms(kind)))
for kind in ("pre-norm", "post-norm"):
    last = [round(grad_norms(kind, n)[-1], 4) for n in (2, 4, 8, 16)]
    print(f"last block, {kind}, as N grows:", last)
