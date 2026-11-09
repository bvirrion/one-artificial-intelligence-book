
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


def residual_scale_(model):
    """Scale the last linear map of every residual branch by 1/sqrt(2N): each of the 2N branches then adds 1/(2N)
    of the variance it added before, and the stream's variance stays bounded whatever the depth."""
    factor = (2 * len(model.blocks)) ** -0.5
    with torch.no_grad():
        for block in model.blocks:
            block.attention.out.weight.mul_(factor)
            block.feed_forward[2].weight.mul_(factor)


print(f"{'blocks':>6}{'first loss':>12}{'scaled':>9}   std after the last block: default, scaled")
for N in (1, 2, 4, 8, 16, 24):
    torch.manual_seed(1)
    model = GPT(GPTConfig(N_V, d=64, heads=4, layers=N, block_size=32))
    default = first_loss(model), stream_std(model)[0][-1]
    residual_scale_(model)
    scaled = first_loss(model), stream_std(model)[0][-1]
    print(f"{N:6d}{default[0]:12.4f}{scaled[0]:9.4f}   {default[1]:.3f}, {scaled[1]:.3f}")
