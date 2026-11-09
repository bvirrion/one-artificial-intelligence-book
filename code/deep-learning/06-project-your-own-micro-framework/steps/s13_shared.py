import numpy as np
import torch
from lab.micro import SGD, Linear, Module, Tensor, cross_entropy, manual_seed


class Tied(Module):
    def __init__(self):
        super().__init__()
        self.encode = Linear(4, 4)
        self.decode = Linear(4, 4)
        self.decode.weight = self.encode.weight

    def forward(self, x):
        return self.decode(self.encode(x).relu())


class TiedTorch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encode, self.decode = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
        self.decode.weight = self.encode.weight

    def forward(self, x):
        return self.decode(self.encode(x).relu())


x, y = np.random.default_rng(0).normal(size=(8, 4)), np.arange(8) % 4
for name, walk in (("each once", lambda m: m.parameters()), ("naive walk", lambda m: [p for _, p in m._walk()])):
    manual_seed(0)
    ours = Tied()
    theirs = TiedTorch().double()
    theirs.load_state_dict({k: torch.tensor(v) for k, v in ours.state_dict().items()})
    opt = SGD(walk(ours), lr=0.1)
    sgd = torch.optim.SGD(theirs.parameters(), lr=0.1)
    opt.zero_grad()
    cross_entropy(ours(Tensor(x)), y).backward()
    opt.step()
    sgd.zero_grad()
    torch.nn.functional.cross_entropy(theirs(torch.tensor(x)), torch.tensor(y)).backward()
    sgd.step()
    gap = np.abs(ours.encode.weight.data - theirs.encode.weight.detach().numpy()).max()
    print(f"{name:10s}  {len(walk(ours))} entries  weight off from PyTorch's by {gap:.1e}")
