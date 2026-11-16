"""Where a split can leak. A stepper that reads the whole state at once (an MLP on all 40
values) is trained on one run of 20 units, three ways: test steps drawn at random from the
same run, the run's last fifth held out, and a different run. Not cached: seconds each."""
import l96
import numpy as np
import torch

torch.manual_seed(0)
run = torch.tensor(l96.run(l96.attractor(7), 400)[:, 0], dtype=torch.float32)
other = torch.tensor(l96.run(l96.attractor(99, 20), 40), dtype=torch.float32)
x, y = run[:-1], run[1:]


def fit(train):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(40, 256), torch.nn.Tanh(),
                              torch.nn.Linear(256, 256), torch.nn.Tanh(),
                              torch.nn.Linear(256, 40))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for _ in range(4000):
        i = train[torch.randint(0, len(train), (64,))]
        loss = ((x[i] + 0.5 * net((x[i] - 2.3) / 3.6) - y[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lambda s: s + 0.5 * net((s - 2.3) / 3.6)


order = torch.as_tensor(np.random.default_rng(0).permutation(400))
splits = {"random steps": (order[:320], order[320:]),
          "last fifth": (torch.arange(320), torch.arange(320, 400))}
for name, (train, test) in splits.items():
    step = fit(train)
    with torch.no_grad():
        err = [((step(a) - b) ** 2).mean().sqrt() for a, b in
               ((x[train], y[train]), (x[test], y[test]), (other[:-1], other[1:]))]
    print(f"{name:12s}: one-step error on training {err[0]:.3f}, test {err[1]:.3f}, "
          f"another run {err[2]:.3f}")
