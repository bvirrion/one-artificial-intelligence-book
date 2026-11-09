import math

import torch
from lab.gpt import GPT, GPTConfig
from lab.invariants import cross_entropy

N_V = 528  # the series' tokenizer
g = torch.Generator().manual_seed(0)
x, y = torch.randint(N_V, (8, 32), generator=g), torch.randint(N_V, (8, 32), generator=g)  # random tokens


@torch.no_grad()
def first_loss(model):
    """The loss of an untrained model on random tokens, which it cannot predict: ln(n_v) if it guesses evenly."""
    return cross_entropy(model(x), y).item()


@torch.no_grad()
def stream_std(model):
    """The standard deviation of the residual stream after each block, read by forward hooks, and of the features
    the head reads, after the last norm."""
    stds = []
    hooks = [block.register_forward_hook(lambda module, args, out: stds.append(out.std().item()))
             for block in model.blocks]
    features = model.features(x)
    for hook in hooks:
        hook.remove()
    return stds, features.std().item()


print(f"ln {N_V} = {math.log(N_V):.4f}")
torch.manual_seed(1)
model = GPT(GPTConfig(N_V, d=64, heads=4, layers=24, block_size=32))
stds, features = stream_std(model)
with torch.no_grad():
    embedded = (model.token(x) + model.position(torch.arange(32))).std().item()
print(f"24 blocks: the stream's std after the embeddings {embedded:.3f}, then after blocks 1, 2, 4, 8, 16, 24:",
      ", ".join(f"{stds[n - 1]:.3f}" for n in (1, 2, 4, 8, 16, 24)))
print(f"after the last norm, what the head reads: std {features:.3f}; first loss {first_loss(model):.4f}")
