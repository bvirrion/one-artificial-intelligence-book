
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


@torch.no_grad()
def branch_variances(model):
    """The variance each residual branch adds: the output of every attention and feed-forward network."""
    out = []
    hooks = [m.register_forward_hook(lambda module, args, o: out.append(o.var().item()))
             for block in model.blocks for m in (block.attention, block.feed_forward)]
    model(x)
    for hook in hooks:
        hook.remove()
    return out


for d in (64, 128):
    torch.manual_seed(1)
    model = GPT(GPTConfig(N_V, d=d, heads=4, layers=24, block_size=32))
    stds, _ = stream_std(model)
    with torch.no_grad():
        start = (model.token(x) + model.position(torch.arange(32))).var().item()
    added = branch_variances(model)  # two per block: if the branches are independent, the variances add
    print(f"d = {d}: each branch adds a variance of {sum(added) / len(added):.5f} on average")
    for n in (1, 4, 16, 24):
        predicted = start + sum(added[: 2 * n])
        print(f"  after {n:2d} blocks: measured variance {stds[n - 1] ** 2:.5f}, sum of the parts {predicted:.5f}")
