import numpy as np
import torch

torch.set_num_threads(1)


def tasks(count, k, rng):
    """count sine waves, amplitude in [0.1, 5] and phase in [0, pi], each sampled at k points of [-5, 5]."""
    amp, phase = rng.uniform(0.1, 5, (count, 1, 1)), rng.uniform(0, np.pi, (count, 1, 1))
    x = rng.uniform(-5, 5, (count, k, 1))
    f = lambda x: torch.tensor(amp * np.sin(x - phase), dtype=torch.float32)  # noqa: E731
    return torch.tensor(x, dtype=torch.float32), f(x), lambda x: (torch.tensor(x, dtype=torch.float32), f(x))


def init(seed):
    """A net with two hidden layers of 40, its parameters as a list."""
    torch.manual_seed(seed)
    shapes = [(1, 40), (1, 40), (40, 40), (1, 40), (40, 1), (1, 1)]
    return [(torch.randn(s) * (2 / s[0]) ** 0.5 if i % 2 == 0 else torch.zeros(s)).requires_grad_()
            for i, s in enumerate(shapes)]


def forward(params, x):
    """x is (tasks, points, 1); each parameter is shared, or has a leading axis with one copy per task."""
    w1, b1, w2, b2, w3, b3 = params
    h = torch.relu(x @ w1 + b1)
    return torch.relu(h @ w2 + b2) @ w3 + b3


def adapt(theta, x, y, alpha=0.01, steps=1, create_graph=True):
    """Gradient steps on each task's own points, from the shared theta: one copy of the parameters per task."""
    params = [p.expand(len(x), *p.shape) for p in theta]
    for _ in range(steps):
        loss = ((forward(params, x) - y) ** 2).mean((1, 2)).sum()
        grads = torch.autograd.grad(loss, params, create_graph=create_graph)
        params = [p - alpha * g for p, g in zip(params, grads, strict=True)]
    return params


def maml(iterations, seed=0, batch=25, k=10, create_graph=True):
    """Meta-train theta so that one step on k points of a new wave fits it: the loss is measured after the step."""
    theta, rng = init(seed), np.random.default_rng(seed)
    opt = torch.optim.Adam(theta, lr=1e-3)
    for _ in range(iterations):
        x, y, more = tasks(batch, k, rng)
        x2, y2 = more(rng.uniform(-5, 5, (batch, k, 1)))  # fresh points of the same waves
        loss = ((forward(adapt(theta, x, y, create_graph=create_graph), x2) - y2) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return theta


def pretrain(iterations, seed=0, batch=25, k=10):
    """The baseline: the same net fitted to all the waves at once, with no step inside."""
    theta, rng = init(seed), np.random.default_rng(seed)
    opt = torch.optim.Adam(theta, lr=1e-3)
    for _ in range(iterations):
        x, y, _ = tasks(batch, k, rng)
        loss = ((forward(theta, x) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return theta


def evaluate(theta, steps, alpha=0.01, count=500, k=10, seed=1):
    """Mean squared error on 100 points of each of 500 new waves, after steps on k points of each."""
    x, y, more = tasks(count, k, np.random.default_rng(seed))
    x_test, y_test = more(np.repeat(np.linspace(-5, 5, 100)[None, :, None], count, 0))
    params = adapt(theta, x, y, alpha, steps, create_graph=False)
    with torch.no_grad():
        return ((forward(params, x_test) - y_test) ** 2).mean().item()


for name, theta in (("MAML", maml(3000)), ("pretrained", pretrain(3000))):
    errors = [evaluate(theta, steps) for steps in (0, 1, 10)]
    print(f"{name:10s}, 3,000 iterations: error before adapting {errors[0]:.3f}; after 1 step on 10 points "
          f"{errors[1]:.3f}; after 10 steps {errors[2]:.3f}")
    print(f"{name:10s}, one step with other sizes: " + ", ".join(f"{a} {evaluate(theta, 1, a):.3f}"
                                                                 for a in (0.001, 0.003, 0.03)))
