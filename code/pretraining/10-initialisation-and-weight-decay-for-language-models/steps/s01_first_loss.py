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


print(f"ln {N_V} = {math.log(N_V):.4f}")
print(f"{'blocks':>6}{'parameters':>12}{'first loss':>12}{'excess':>9}")
for N in (1, 2, 4, 8, 16, 24):
    torch.manual_seed(1)
    model = GPT(GPTConfig(N_V, d=64, heads=4, layers=N, block_size=32))
    loss = first_loss(model)
    print(f"{N:6d}{sum(p.numel() for p in model.parameters()):12,d}{loss:12.4f}{loss - math.log(N_V):9.4f}")
