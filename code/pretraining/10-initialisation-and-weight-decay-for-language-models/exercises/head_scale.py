"""Exercise 5: the first loss of an untrained model whose head is drawn with a given standard deviation, against
ln(n_v) + s^2/2, where s is the measured standard deviation of the logits."""
import math

import torch
from lab.gpt import GPT, GPTConfig
from lab.invariants import cross_entropy

g = torch.Generator().manual_seed(0)
x, y = torch.randint(528, (8, 32), generator=g), torch.randint(528, (8, 32), generator=g)
print(f"{'head std':>9}{'logit std s':>13}{'first loss':>12}{'ln n_v + s^2/2':>16}")
for std in (0.02, 0.1, 0.3, 1.0, 3.0):
    torch.manual_seed(1)
    model = GPT(GPTConfig(528, d=64, heads=4, layers=8, block_size=32))
    torch.nn.init.normal_(model.head.weight, std=std)
    with torch.no_grad():
        logits = model(x)
        loss = cross_entropy(logits, y).item()
    s = logits.std().item()
    print(f"{std:9.2f}{s:13.3f}{loss:12.3f}{math.log(528) + s * s / 2:16.3f}")
