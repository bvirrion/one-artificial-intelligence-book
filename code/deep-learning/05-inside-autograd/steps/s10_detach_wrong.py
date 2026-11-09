import torch
from sklearn.datasets import load_digits
from torch import nn

digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
Y = torch.tensor(digits.target)


class Net(nn.Module):
    def __init__(self, stop):
        super().__init__()
        self.a, self.b, self.stop = nn.Linear(64, 32), nn.Linear(32, 10), stop

    def forward(self, x):
        h = torch.relu(self.a(x))
        return self.b(h.detach() if self.stop else h)


for stop in (False, True):
    torch.manual_seed(0)
    net = Net(stop)
    first = net.a.weight.detach().clone()
    opt = torch.optim.SGD(net.parameters(), lr=0.5)
    for _ in range(200):
        loss = nn.functional.cross_entropy(net(X), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (net(X).argmax(1) == Y).float().mean().item()
    print(f"detach {stop!s:5}: train acc {acc:.3f}, a.grad {net.a.weight.grad is not None}, "
          f"a moved {not torch.equal(first, net.a.weight)}")
    for name, p in net.named_parameters():
        if p.grad is None or p.grad.abs().sum() == 0:
            print("   no gradient reached", name)
