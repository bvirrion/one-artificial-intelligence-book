import os
import subprocess
import sys

import torch
import torch.nn.functional as F
from lab.ddp import all_reduce_mean, connect, digest

PORT, D, H, PER_RANK, STEPS, WORLD = 29625, 16, 64, 8, 200, 4
SHAPES = {"first": (D, H), "second": (H, H), "third": (H, 1)}


class Net(torch.nn.Module):
    def __init__(self, names):
        super().__init__()
        for name in names:  # registered in the order given: that is the order of parameters()
            torch.manual_seed(sorted(SHAPES).index(name))  # each layer's weights do not depend on that order
            self.add_module(name, torch.nn.Linear(*SHAPES[name]))

    def forward(self, x):
        return self.third(torch.tanh(self.second(torch.tanh(self.first(x)))))


def worker(rank, port):
    group = connect(rank, WORLD, port, timeout=60)
    model = Net(set(SHAPES))  # a set of names: its order follows PYTHONHASHSEED
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    torch.manual_seed(0)
    teacher, x_val = torch.randn(D, 1), torch.randn(256, D)
    g = torch.Generator().manual_seed(2)
    for _ in range(STEPS):
        x = torch.randn(WORLD * PER_RANK, D, generator=g)[rank * PER_RANK : (rank + 1) * PER_RANK]
        loss = F.mse_loss(model(x), torch.sin(x @ teacher / 4))
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())  # flattens the gradients in this rank's order
        opt.step()
    with torch.no_grad():
        val = F.mse_loss(model(x_val), torch.sin(x_val @ teacher / 4)).item()
    print(f"rank {rank}: layers {','.join(n for n, _ in model.named_children())}, weights {digest(model)}, "
          f"validation loss {val:.4f}")


if __name__ == "__main__" and len(sys.argv) > 1:
    worker(int(sys.argv[1]), int(sys.argv[2]))
    sys.exit()
for same in (True, False):
    print("PYTHONHASHSEED=0 on every rank" if same else "PYTHONHASHSEED=rank, a different value per rank")
    port = PORT + same
    procs = [subprocess.Popen([sys.executable, __file__, str(r), str(port)], stdout=subprocess.PIPE, text=True,
                              env={**os.environ, "PYTHONHASHSEED": "0" if same else str(r)}) for r in range(WORLD)]
    for p in procs:
        print("  " + p.communicate(timeout=120)[0].strip())
