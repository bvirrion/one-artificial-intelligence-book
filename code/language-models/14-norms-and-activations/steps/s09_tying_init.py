import math

import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.gpt import GPT
from lab.modern import tie_head
from torch import nn

g = torch.Generator().manual_seed(0)
x, y = torch.randint(SMALL.vocab_size, (2, 8, 16), generator=g)
for name in ("lab init, untied", "lab init, tied", "default table, tied"):
    torch.manual_seed(1)
    model = GPT(SMALL)
    if name == "default table, tied":
        model.token = nn.Embedding(SMALL.vocab_size, SMALL.d)  # PyTorch's own init: standard deviation 1
    if "tied" in name and "untied" not in name:
        tie_head(model)
    with torch.no_grad():
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    print(f"{name:20s} first loss {loss:6.3f}  (ln n_v = {math.log(SMALL.vocab_size):.3f})")
